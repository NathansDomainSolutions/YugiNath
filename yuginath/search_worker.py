"""Keep speculative native engine calls and inference outside the real duel process."""

from multiprocessing import get_context
from time import monotonic

import numpy as np

from .lookahead import SearchOptions, choose_action, is_search_decision


def _serve(conn, init, init_args, options):
    try:
        predict = init(*init_args)
        conn.send(None)  # Engine, parameters, and compiled shapes are ready.
        while True:
            duel, priors, states, deadline = conn.recv()
            seed = ((int(duel.config[0]) << 32) | len(duel.responses)) if options.stochastic else 0
            result = choose_action(
                duel, priors, states, predict, budget_s=deadline - monotonic() - 0.025,
                options=options, seed=seed,
            )
            conn.send(result)
    except EOFError:
        pass
    except Exception as exc:
        conn.send(f"{type(exc).__name__}: {exc}")
    finally:
        conn.close()


class SearchWorker:
    """A warmed spawn process. Kill only this child if it blocks in native code."""

    def __init__(self, init, init_args, options=SearchOptions()):
        self.options = options
        self.init = init
        self.init_args = init_args
        self.proc = None
        self.conn = None
        self.ready = False
        self.init_error = None
        self.late_since = None

    def _start(self):
        ctx = get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, self.init, self.init_args, self.options), daemon=True)
        try:
            self.proc.start()
        finally:
            child.close()

    def _handshake(self, timeout):
        if not self.conn.poll(timeout):
            return False
        error = self.conn.recv()
        if error:
            self.init_error = error
            self._stop()
            return False
        self.ready = True
        return True

    def _stop(self, *, wait=False):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if self.proc is not None and self.proc.pid is not None:
            if self.proc.is_alive():
                self.proc.kill()
            # A timed-out decision must never wait for a blocked child. The
            # next spawn reaps finished multiprocessing children automatically.
            if wait:
                self.proc.join(timeout=2.0)
        self.proc = None
        self.ready = False
        self.late_since = None

    def __enter__(self):
        # Initial warmup is outside gameplay and its latency accounting.
        try:
            self._start()
            if not self._handshake(120.0) and self.init_error is None:
                self._stop()
                self.init_error = "worker initialization timed out"
        except Exception as exc:
            self._stop()
            self.init_error = f"{type(exc).__name__}: {exc}"
        return self

    def __exit__(self, *exc):
        self._stop(wait=True)

    def choose(self, duel, priors, states, *, budget_s=1.5):
        deadline = monotonic() + budget_s
        greedy = int(np.argmax(priors[:duel.num_options]))
        try:
            if not is_search_decision(duel, self.options):
                return greedy, "skipped"
            if self.init_error is not None:
                return greedy, f"error: {self.init_error}"
            if self.proc is None:
                self._start()
            if not self.ready and not self._handshake(0):
                return greedy, f"error: {self.init_error or 'replacement worker warming up'}"
            if monotonic() >= deadline:
                return greedy, "timeout"
            if self.late_since is not None:
                if not self.conn.poll(0):
                    if monotonic() - self.late_since >= 5.0:
                        self._stop()
                    return greedy, "timeout"
                late_result = self.conn.recv()
                self.late_since = None
                if isinstance(late_result, str):
                    raise RuntimeError(late_result)
            self.conn.send((duel.snapshot(), priors, states, deadline))
            if self.conn.poll(max(0.0, deadline - monotonic())):
                result = self.conn.recv()
                if isinstance(result, str):
                    raise RuntimeError(result)
                if monotonic() <= deadline:
                    return result
            else:
                # Let cooperative cancellation finish without recompiling the
                # policy. The next decision discards this late response.
                self.late_since = monotonic()
            return greedy, "timeout"
        except Exception as exc:
            self._stop()
            return greedy, f"error: {type(exc).__name__}: {exc}"
