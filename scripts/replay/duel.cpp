// A synchronous, owned instance of the same simulator and observation writer
// as the YGOPro-v1 envpool target. No worker pools are needed for branching.
#include "ygoenv/ygopro/ygopro.h"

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

class ReplayDuel : public ygopro::YGOProEnvImpl {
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

    py::tuple respond(int action) {
        if (done_ || action < 0 || static_cast<size_t>(action) >= legal_actions_.size()) {
            throw std::invalid_argument("Illegal replay action");
        }
        step(action);
        return current();
    }

private:
    static py::object batched(const TArray<uint8_t>& value) {
        auto shape = value.Shape();
        shape.insert(shape.begin(), 1);
        // No base object means pybind copies; subsequent steps never mutate
        // the observation held by a Python caller.
        return py::array_t<uint8_t>(shape, static_cast<const uint8_t*>(value.Data()));
    }
};

PYBIND11_MODULE(_ygoreplay, m) {
    m.def("init_module", &ygopro::init_module);
    py::class_<ReplayDuel>(m, "Duel")
        .def(py::init<uint32_t, const std::string&, const std::string&, int, int, bool>())
        .def("start", &ReplayDuel::start)
        .def("step", &ReplayDuel::respond);
}
