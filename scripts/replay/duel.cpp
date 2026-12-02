// A synchronous, owned instance of the same simulator and observation writer
// as the YGOPro-v1 envpool target. No worker pools are needed for branching.
#include "ygoenv/ygopro/ygopro.h"
#include "ygopro-core/card.h"
#include "ygopro-core/field.h"

#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using ygopro::YGOProEnvSpec;

static YGOProEnvSpec make_spec(const std::string& deck1, const std::string& deck2,
                               int max_options, int history, bool oppo_info) {
    auto config = YGOProEnvSpec::kDefaultConfig;
    config["deck1"_] = deck1;
    config["deck2"_] = deck2;
    config["play_mode"_] = "self";
    config["max_options"_] = max_options;
    config["n_history_actions"_] = history;
    config["oppo_info"_] = oppo_info;
    return YGOProEnvSpec(config);
}

// Same initial RNG draw as env_id=0 in YGOProEnv's constructor.
static uint64_t initial_seed(uint32_t seed) {
    std::mt19937 gen(seed);
    return std::uniform_int_distribution<uint64_t>(0, 0xffffffff)(gen);
}

namespace ygopro {
class ReplayDuel : public YGOProEnvImpl {
public:
    ReplayDuel(uint32_t seed, const std::string& deck1, const std::string& deck2,
               int max_options, int history, bool oppo_info)
        : YGOProEnvImpl(make_spec(deck1, deck2, max_options, history, oppo_info),
                        initial_seed(seed)) {}

    ~ReplayDuel() {
        // The core releases completed duels in _duel_end. Search typically
        // discards its branches before that point.
        if (duel_started_) {
            delete reinterpret_cast<duel*>(pduel_);
        }
    }

    py::tuple current() {
        std::vector<Array> buffers;
        for (auto spec : spec_.state_spec.AllValues<ShapeSpec>()) {
            // Envpool replaces the variable player dimension by one in selfplay.
            if (!spec.shape.empty() && spec.shape[0] == -1) spec.shape[0] = 1;
            buffers.emplace_back(spec);
        }
        State state(std::move(buffers));
        WriteState(state);
        py::dict obs;
        obs["global_"] = batched(state["obs:global_"_]);
        obs["cards_"] = batched(state["obs:cards_"_]);
        obs["actions_"] = batched(state["obs:actions_"_]);
        obs["h_actions_"] = batched(state["obs:h_actions_"_]);
        obs["mask_"] = spec_.config["oppo_info"_] ? batched(state["obs:mask_"_]) : py::none();
        return py::make_tuple(obs, int(to_play_), legal_actions_.size(), done_,
                              done_ ? py::cast(int(winner_)) : py::none(), turn_count_);
    }

    py::tuple start() {
        reset();
        return current();
    }

    using PositionCard = std::tuple<uint32_t, int, int, int, int, int, int>;

    py::tuple start_position(const std::vector<PositionCard>& cards, int lp0, int lp1,
                             int turn, int turn_player, int phase, int actor, bool chain) {
        if (pduel_ || turn < 1 || turn > 65535 || turn_player < 0 || turn_player > 1 ||
            actor < 0 || actor > 1 || lp0 < 0 || lp1 < 0) {
            throw std::invalid_argument("Invalid puzzle position");
        }
        int resume;
        switch (phase) {
            case PHASE_DRAW: resume = 4; break;
            case PHASE_STANDBY: resume = 6; break;
            case PHASE_MAIN1: resume = 8; break;
            case PHASE_BATTLE_START:
            case PHASE_BATTLE_STEP:
            case PHASE_BATTLE: resume = 11; break;
            case PHASE_MAIN2: resume = 14; break;
            case PHASE_END: resume = 17; break;
            default: throw std::invalid_argument("Unsupported puzzle phase");
        }

        pduel_ = YGO_CreateDuel(dist_int_(gen_));
        duel_started_ = true;
        auto* pd = reinterpret_cast<duel*>(pduel_);
        auto* field = pd->game_field;
        field->core.duel_rule = CURRENT_RULE;
        field->infos.turn_id = turn;
        field->infos.turn_player = tp_ = turn_player;
        field->infos.phase = current_phase_ = phase;
        field->infos.turn_id_by_player[0] = (turn + 1) / 2;
        field->infos.turn_id_by_player[1] = turn / 2;
        turn_count_ = turn;
        to_play_ = actor;
        play_mode_ = ygopro::kSelfPlay;
        winner_ = 255;
        done_ = false;
        history_actions_1_.Zero();
        history_actions_2_.Zero();
        lp_[0] = lp0;
        lp_[1] = lp1;
        for (int p = 0; p < 2; ++p) {
            YGO_SetPlayerInfo(pduel_, p, lp_[p], 0, 1);
            players_[p] = std::make_unique<ygopro::GreedyAI>(nickname_[p], lp_[p], p, false);
        }
        // Same placement operations as Debug.AddCard. Add hosts before their
        // materials, and append pile cards in sequence order.
        for (auto [code, owner, player, location, seq, pos, material] : cards) {
            if (!ygopro::card_ids_.count(code) || owner < 0 || owner > 1 ||
                player < 0 || player > 1 || seq < 0 || seq > 255) {
                throw std::invalid_argument("Invalid puzzle card");
            }
            if (material >= 0) {
                auto* host = field->get_field_card(player, location, seq);
                if (!host || !(host->data.type & TYPE_XYZ)) {
                    throw std::invalid_argument("Puzzle material has no Xyz host");
                }
                auto* overlay = pd->new_card(code);
                overlay->owner = owner;
                host->xyz_add(overlay);
                continue;
            }
            int slot = location == LOCATION_DECK ? SEQ_DECKTOP : seq;
            if ((location == LOCATION_MZONE && seq >= 7) || (location == LOCATION_SZONE && seq >= 8) ||
                !field->is_location_useable(player, location, slot)) {
                throw std::invalid_argument("Unavailable puzzle zone");
            }
            auto* placed = pd->new_card(code);
            placed->owner = owner;
            placed->sendto_param.position = pos;
            field->add_card(player, placed, location, slot,
                            location == LOCATION_SZONE && seq < 5 &&
                            (seq == 0 || seq == 4) && (placed->data.type & TYPE_PENDULUM) &&
                            (pos & POS_FACEUP));
            if (placed->current.location != location) {
                throw std::invalid_argument("Puzzle card redirected to another zone");
            }
            placed->current.position = pos;
            if (location == LOCATION_MZONE) placed->set_status(STATUS_PROC_COMPLETE, TRUE);
            if (!(location & LOCATION_ONFIELD) || (pos & POS_FACEUP)) {
                placed->enable_field_effect(true);
                field->adjust_instant();
            }
        }
        for (int p = 0; p < 2; ++p) {
            field->core.shuffle_hand_check[p] = FALSE;
            field->core.shuffle_deck_check[p] = FALSE;
        }
        field->adjust_all();
        if (chain) {
            // Reopen priority for free-chain effects. Prior links and their
            // event-specific conditions cannot be recovered from a board.
            field->add_process(PROCESSOR_QUICK_EFFECT, 2, nullptr, nullptr, 0, actor);
            field->add_process(PROCESSOR_POINT_EVENT, 10, nullptr, nullptr, 0, 0);
        }
        field->add_process(PROCESSOR_TURN, resume, nullptr, nullptr, turn_player, 0);
        int expected = chain ? MSG_SELECT_CHAIN : resume == 11 ? MSG_SELECT_BATTLECMD : MSG_SELECT_IDLECMD;
        read_position_root(expected, actor);
        return current();
    }

    py::list position_actions() {
        py::list result;
        auto* field = reinterpret_cast<duel*>(pduel_)->game_field;
        for (const auto& action : legal_actions_) {
            uint32_t code = 0;
            if (!action.spec_.empty()) {
                auto [player, loc, seq, material] = ygopro::spec_to_ls(to_play_, action.spec_);
                auto* source = field->get_field_card(player, loc, seq);
                if (source && std::isalpha(action.spec_.back())) {
                    source = material < source->xyz_materials.size() ? source->xyz_materials[material] : nullptr;
                }
                if (source) code = source->data.code;
            }
            result.append(py::make_tuple(int(action.act_), int(action.phase_), action.spec_,
                                         action.effect_, action.cid_, code));
        }
        return result;
    }

    // Full board in start_position's card format, for no-peek offline tests:
    // (cards, lp0, lp1, turn, turn_player, phase).
    py::tuple dump_position() {
        if (!pduel_) throw std::runtime_error("No duel");
        auto* field = reinterpret_cast<duel*>(pduel_)->game_field;
        std::vector<PositionCard> cards;
        auto add = [&](card* c, int p, int loc, int seq, int material) {
            cards.emplace_back(c->data.code, int(c->owner), p, loc, seq, int(c->current.position), material);
        };
        auto pile = [&](const std::vector<card*>& list, int p, int loc) {
            for (size_t i = 0; i < list.size(); ++i) if (list[i]) add(list[i], p, loc, int(i), -1);
        };
        for (int p = 0; p < 2; ++p) {
            auto& pl = field->player[p];
            pile(pl.list_main, p, LOCATION_DECK);
            pile(pl.list_hand, p, LOCATION_HAND);
            for (int zone = 0; zone < 2; ++zone) {
                auto& list = zone ? pl.list_szone : pl.list_mzone;
                int loc = zone ? LOCATION_SZONE : LOCATION_MZONE;
                for (size_t i = 0; i < list.size(); ++i) {
                    if (!list[i]) continue;
                    add(list[i], p, loc, int(i), -1);
                    for (size_t k = 0; k < list[i]->xyz_materials.size(); ++k)
                        add(list[i]->xyz_materials[k], p, loc, int(i), int(k));
                }
            }
            pile(pl.list_grave, p, LOCATION_GRAVE);
            pile(pl.list_remove, p, LOCATION_REMOVED);
            pile(pl.list_extra, p, LOCATION_EXTRA);
        }
        return py::make_tuple(cards, int(field->player[0].lp), int(field->player[1].lp),
                              int(field->infos.turn_id), int(field->infos.turn_player),
                              int(field->infos.phase));
    }

    py::tuple position_history(int player) {
        auto& history = player == 0 ? history_actions_1_ : history_actions_2_;
        auto shape = history.Shape();
        py::array_t<uint8_t> rows({shape[0], shape[1]});
        std::memcpy(rows.mutable_data(), history.Data(), shape[0] * shape[1]);
        return py::make_tuple(rows, int(player == 0 ? ha_p_1_ : ha_p_2_));
    }

    bool has_open_chain() const {
        if (!duel_started_) return false;
        const auto& core = reinterpret_cast<duel*>(pduel_)->game_field->core;
        return !core.current_chain.empty() || !core.new_chains.empty();
    }

    void set_position_history(int player, py::array_t<uint8_t, py::array::c_style> rows, int cursor) {
        auto& history = player == 0 ? history_actions_1_ : history_actions_2_;
        if (player < 0 || player > 1 || cursor < 0 || cursor >= n_history_actions_ ||
            rows.ndim() != 2 || rows.shape(0) != n_history_actions_ || rows.shape(1) != history.Shape()[1]) {
            throw std::invalid_argument("Invalid puzzle history");
        }
        history.Assign(rows.data(), rows.size());
        (player == 0 ? ha_p_1_ : ha_p_2_) = cursor;
    }

    py::tuple respond(int action) {
        if (done_ || action < 0 || static_cast<size_t>(action) >= legal_actions_.size()) {
            throw std::invalid_argument("Illegal replay action");
        }
        step(action);
        return current();
    }

private:
    void read_position_root(int expected, int actor) {
        // Unlike next(), preserve a root menu even if only one action was
        // generated. Never auto-advance to a different reconstructed prompt.
        while (duel_started_) {
            const auto res = YGO_Process(pduel_);
            dl_ = res & PROCESSOR_BUFFER_LEN;
            eng_flag_ = res & PROCESSOR_FLAG;
            if (dl_) {
                if (dl_ > sizeof(data_)) throw std::runtime_error("Oversized puzzle message");
                YGO_GetMessage(pduel_, data_);
                dp_ = 0;
                while (dp_ < dl_ && duel_started_) {
                    handle_message();
                    if (legal_actions_.empty()) {
                        if (msg_ == expected) throw std::runtime_error("Puzzle root has no choices");
                        continue;
                    }
                    if (msg_ != expected || to_play_ != actor) {
                        throw std::runtime_error("Puzzle prompt does not match");
                    }
                    if ((msg_ == MSG_SELECT_IDLECMD || msg_ == MSG_SELECT_BATTLECMD) &&
                        data_[dp_ - (msg_ == MSG_SELECT_IDLECMD ? 2 : 1)] &&
                        legal_actions_.back().phase_ != ygopro::ActionPhase::End) {
                        // The training menus suppress direct End when Battle or
                        // Main 2 is offered. The callbacks accept either.
                        legal_actions_.push_back(ygopro::LegalAction::phase(ygopro::ActionPhase::End));
                    }
                    return;
                }
            }
            if (eng_flag_ == PROCESSOR_END) break;
        }
        throw std::runtime_error("Puzzle ended before its root prompt");
    }

    static py::object batched(const TArray<uint8_t>& value) {
        auto shape = value.Shape();
        shape.insert(shape.begin(), 1);
        // No base object means pybind copies; subsequent steps never mutate
        // the observation held by a Python caller.
        return py::array_t<uint8_t>(shape, static_cast<const uint8_t*>(value.Data()));
    }
};
}

PYBIND11_MODULE(_ygoreplay, m) {
    using ygopro::ReplayDuel;
    m.def("init_module", &ygopro::init_module);
    m.def("card_type", [](uint32_t code) -> uint32_t {
        auto found = ygopro::cards_data_.find(code);
        return code && found != ygopro::cards_data_.end() ? found->second.type : 0;
    });
    py::class_<ReplayDuel>(m, "Duel")
        .def(py::init<uint32_t, const std::string&, const std::string&, int, int, bool>())
        .def("start", &ReplayDuel::start)
        .def("start_position", &ReplayDuel::start_position)
        .def("position_actions", &ReplayDuel::position_actions)
        .def("dump_position", &ReplayDuel::dump_position)
        .def("has_open_chain", &ReplayDuel::has_open_chain)
        .def("position_history", &ReplayDuel::position_history)
        .def("set_position_history", &ReplayDuel::set_position_history)
        .def("step", &ReplayDuel::respond);
}
