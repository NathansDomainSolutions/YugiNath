"""The bot server for Dueling Nexus: ygo-agent's ygoinf API, plus game recording.

Same endpoints as ygoinf (POST /v0/duels, POST /v0/duels/{id}/predict), so the
bridge and old Neos builds both work. On top of that:

- every decision the model makes is recorded exactly as the model saw it
- POST /v0/duels/{id}/result tells it who won; the game is then saved to
  runs/nexus/games/ for `python -m yuginath nexus learn`
- when runs/nexus/current.txt names a new checkpoint, the next duel uses it

Runs with ygo-agent's Python (it needs JAX and ygoinf):

    CODE_LIST=runs/play/codes_only.txt external/venv/bin/python -m uvicorn \
        yuginath.nexus_server:app --host 127.0.0.1 --port 3001
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Optional, Union

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402
from fastapi import Body, FastAPI  # noqa: E402
from fastapi import Path as PathParam  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import PlainTextResponse  # noqa: E402

from ygoinf import features as F  # noqa: E402

# The model's card table size (train.num_embeddings). ygoinf hardcodes the old
# 999-card table, so build its agent with ours.
import ygoinf.jax_inf as _jax_inf  # noqa: E402
from ygoai.rl.jax.agent import RNNAgent as _RNNAgent  # noqa: E402

_NUM_EMBEDDINGS = int(os.environ.get("YUGINATH_NUM_EMBEDDINGS", "16384")) or None


def _create_agent():
    return _RNNAgent(num_layers=2, rnn_channels=512, use_history=True, rnn_type="lstm", num_channels=128,
                     film=True, noam=True, version=2, embedding_shape=_NUM_EMBEDDINGS)


_jax_inf.create_agent = _create_agent
from ygoinf.models import (  # noqa: E402
    ActionPredict,
    DuelCreateResponse,
    DuelPredictErrorResponse,
    DuelPredictRequest,
    DuelPredictResponse,
    MsgResponse,
)
from .nexus_search import PositionWorker, SearchRequest, ROOT_MESSAGES, record_reveals  # noqa: E402

ROOT = Path(os.environ.get("YUGINATH_ROOT", Path(__file__).resolve().parents[1]))
NEXUS = ROOT / "runs" / "nexus"
GAMES = NEXUS / "games"
POINTER = NEXUS / "current.txt"
STATE_EXPIRE = 3 * 3600
SEARCH_WORKER = PositionWorker()


def search_key(checkpoint):
    return (
        ROOT.resolve(), checkpoint,
        Path(os.environ.get("CODE_LIST", ROOT / "runs/play/codes_only.txt")).resolve(),
        Path(os.environ.get("YUGINATH_NATIVE_CODE_LIST", ROOT / "pools/code_list_tcg.txt")).resolve(),
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Model:
    """The checkpoint in use, reloaded when runs/nexus/current.txt changes."""

    def __init__(self):
        self.lock = threading.Lock()
        self.path: Optional[Path] = None
        self.sha = ""
        self.predictor = None

    def wanted(self) -> Path:
        if POINTER.exists():
            return Path(POINTER.read_text().strip())
        return Path(os.environ["CHECKPOINT"])

    def ensure(self):
        want = self.wanted().resolve()
        with self.lock:
            if want != self.path:
                self.predictor = F.Predictor.load(str(want), 1)
                self.path, self.sha = want, sha256_file(want)
                print(f"[nexus] playing with {want.name} ({self.sha[:12]})", flush=True)
            return self.predictor, self.sha, self.path


MODEL = Model()


class Recorder:
    """One stretch of one game, as the model saw it, step by step."""

    def __init__(self, game: str, model_sha: str):
        self.game = game
        self.model_sha = model_sha
        self.steps: list[dict] = []   # model steps only (one legal action means no model call)
        self.pending: Optional[dict] = None  # last model step, waiting to learn which action was taken
        self.started = time.time()

    def chose(self, k: int):
        if self.pending is not None:
            self.pending["action"] = k
            self.steps.append(self.pending)
            self.pending = None

    def save(self, outcome: float) -> Optional[Path]:
        steps = [s for s in self.steps if "action" in s]
        if not steps:
            return None
        GAMES.mkdir(parents=True, exist_ok=True)
        arrays = {k: np.stack([s["obs"][k] for s in steps]) for k in steps[0]["obs"]}
        arrays["action"] = np.array([s["action"] for s in steps], dtype=np.int32)
        arrays["prob"] = np.array([s["probs"][s["action"]] for s in steps], dtype=np.float32)
        arrays["value"] = np.array([s["value"] for s in steps], dtype=np.float32)
        h = hashlib.sha256()
        for k in sorted(arrays):
            h.update(k.encode())
            h.update(np.ascontiguousarray(arrays[k]).tobytes())
        h.update(f"{self.game}:{self.started}".encode())
        gid = h.hexdigest()
        path = GAMES / f"{gid}.npz"
        np.savez_compressed(path, outcome=np.float32(outcome), **arrays)
        path.with_suffix(".json").write_text(json.dumps({
            "id": gid, "game": self.game, "model": self.model_sha, "outcome": outcome,
            "steps": len(steps), "started": self.started, "finished": time.time(),
        }, indent=2))
        print(f"[nexus] saved game {gid[:12]}: {len(steps)} decisions, outcome {outcome:+.0f}", flush=True)
        return path


class Duel:
    def __init__(self, game: str):
        predictor, sha, self.checkpoint = MODEL.ensure()
        self.predictor = predictor
        self.state = F.PredictState()
        self.state.rstate = F.init_rstate()
        self.rec = Recorder(game, sha)
        self.stamp = time.time()
        self.lock = threading.Lock()
        self.revealed = Counter()


DUELS: dict[str, Duel] = {}


def expire():
    while True:
        now = time.time()
        for k, d in list(DUELS.items()):
            if now - d.stamp > STATE_EXPIRE:
                DUELS.pop(k, None)
        time.sleep(600)


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def startup():
    F.init_code_list(os.environ.get("CODE_LIST", str(ROOT / "runs/play/codes_only.txt")))
    _, _, checkpoint = MODEL.ensure()
    if checkpoint.suffix == ".flax_model" and search_budget() > 0 and any(
        search_enabled(msg) for msg in ROOT_MESSAGES
    ):
        SEARCH_WORKER.warm(search_key(checkpoint))
    threading.Thread(target=expire, daemon=True).start()


@app.on_event("shutdown")
def shutdown():
    SEARCH_WORKER.close()


def search_budget():
    budget = float(os.environ.get("YUGINATH_SEARCH_BUDGET", "0"))
    return budget if math.isfinite(budget) and budget > 0 else 0.0


def search_enabled(message):
    if message == "select_chain":
        return os.environ.get("YN_SEARCH_CHAIN", "0") == "1"
    return message in ROOT_MESSAGES and os.environ.get("YN_SEARCH_MAIN", "1") == "1"


@app.get("/", response_class=PlainTextResponse)
def root():
    return "OK"


@app.post("/v0/duels", response_model=DuelCreateResponse)
def create_duel(body: Optional[dict] = Body(None)):
    duel_id = str(uuid.uuid4())
    game = (body or {}).get("game") or duel_id
    DUELS[duel_id] = Duel(str(game))
    return DuelCreateResponse(duelId=duel_id, index=0)


@app.delete("/v0/duels/{duelId}", status_code=204)
def delete_duel(duel_id: str = PathParam(..., alias="duelId")):
    DUELS.pop(duel_id, None)


def predict(duel: Duel, req: DuelPredictRequest) -> MsgResponse:
    """ygoinf.features.predict, keeping the model input and output of each step."""
    state, inp = duel.state, req.input
    if state.index != 0:
        k = F.transform_select_idx(state._probs, req.prev_action_idx, state._action_msg)
        duel.rec.chose(k)
        state.update_history_actions(req.prev_action_idx)

    legal = F.get_legal_actions(inp.action_msg)
    n = len(legal)
    cards, spec_infos = F.encode_cards(inp.cards)
    obs = {
        "cards_": cards,
        "global_": F.encode_global(inp.global_, inp.cards),
        "actions_": F.encode_legal_actions(legal, spec_infos),
        "h_actions_": state.history_actions.encode(inp.global_.turn),
    }
    if n == 1:
        probs, responses, can_finish, win_rate = [1.0], [legal[0].response], [legal[0].can_finish], -1
    else:
        rstate, raw, value = duel.predictor.predict(state.rstate, obs)
        state.rstate = rstate
        duel.rec.pending = {"obs": obs, "probs": list(raw), "value": float(value)}
        probs = F.revert_pad_truncate(list(raw), n)
        probs, responses, can_finish = F.add_skipped_back(probs, legal, inp.action_msg)
        win_rate = (value + 1) / 2
    state.record(inp, obs["actions_"], probs)
    state.index += 1
    return MsgResponse(
        action_preds=[ActionPredict(prob=p, response=r, can_finish=f) for p, r, f in zip(probs, responses, can_finish)],
        win_rate=win_rate,
    )


@app.post("/v0/duels/{duelId}/predict")
def duel_predict(duel_id: str = PathParam(..., alias="duelId"), body: DuelPredictRequest = None
                 ) -> Union[DuelPredictResponse, DuelPredictErrorResponse]:
    duel = DUELS.get(duel_id)
    if duel is None:
        return DuelPredictErrorResponse(error=f"duel {duel_id} not found")
    with duel.lock:
        if body.index != duel.state.index:
            return DuelPredictErrorResponse(error=f"index mismatch: expected {duel.state.index}, got {body.index}")
        duel.stamp = time.time()
        try:
            results = predict(duel, body)
        except Exception as e:  # noqa: BLE001 - report it; the bridge falls back and starts a new duel
            return DuelPredictErrorResponse(error=f"{type(e).__name__}: {e}")
        return DuelPredictResponse(predict_results=results, index=duel.state.index)


@app.post("/search")
def duel_search(body: SearchRequest, duelId: str | None = None):
    """Return an index in the live action list, using the bridge's predict payload."""
    duel_id = duelId or body.duel_id
    duel = DUELS.get(duel_id) if duel_id else Duel("standalone search")
    if duel is None:
        return DuelPredictErrorResponse(error=f"duel {duel_id} not found")
    with duel.lock:
        if duel_id and body.index != duel.state.index:
            return DuelPredictErrorResponse(error=f"index mismatch: expected {duel.state.index}, got {body.index}")
        duel.stamp = time.time()
        try:
            results = predict(duel, body)
        except Exception as exc:
            return DuelPredictErrorResponse(error=f"{type(exc).__name__}: {exc}")
        priors = [p.prob for p in results.action_preds]
        action = max(range(len(priors)), key=priors.__getitem__)
        samples = 0
        try:
            record_reveals(duel.revealed, body.input.cards, body.search_state.opponent_reveals)
            budget = search_budget()
            if (budget and duel.checkpoint.suffix == ".flax_model" and len(priors) > 1
                    and search_enabled(body.input.action_msg.data.msg_type)):
                history = duel.state.history_actions
                proposed, samples = SEARCH_WORKER.choose(
                    search_key(duel.checkpoint), body, priors, duel.state.rstate,
                    (history.h_actions, history.ha_p), duel.revealed, budget,
                )
                if proposed is not None and 0 <= proposed < len(priors) and priors[proposed] >= 0:
                    action = proposed
        except Exception as exc:
            print(f"[nexus search] falling back to policy: {exc}", flush=True)
        return {"action_index": action, "search_samples": samples,
                "predict_results": results, "index": duel.state.index}


@app.post("/v0/duels/{duelId}/result")
def duel_result(duel_id: str = PathParam(..., alias="duelId"), body: dict = Body(...)):
    """winner: 0 = the bot won, 1 = it lost, -1 = draw. last_action_idx: its final choice."""
    duel = DUELS.pop(duel_id, None)
    if duel is None:
        return {"saved": False, "error": "unknown duel"}
    if duel.rec.pending is not None and duel.state._probs is not None and body.get("last_action_idx") is not None:
        try:
            duel.rec.chose(F.transform_select_idx(duel.state._probs, int(body["last_action_idx"]), duel.state._action_msg))
        except Exception:  # noqa: BLE001
            pass
    winner = int(body.get("winner", -1))
    outcome = 1.0 if winner == 0 else -1.0 if winner == 1 else 0.0
    path = duel.rec.save(outcome)
    try:  # card win/loss stats: cheap, and never allowed to break the result
        from yuginath import cardstats
        steps = [st["obs"]["cards_"] for st in duel.rec.steps]
        if steps and outcome != 0:
            mine, theirs = cardstats.cards_seen(np.stack(steps), cardstats.code_list(os.environ["CODE_LIST"]))
            cardstats.record("duelingnexus", mine if outcome > 0 else theirs, theirs if outcome > 0 else mine)
    except Exception as e:  # noqa: BLE001
        print(f"[nexus] card stats skipped: {e}", flush=True)
    return {"saved": path is not None, "game": path.stem if path else None}
