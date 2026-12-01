import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from yuginath import community as c

ROOT = Path(__file__).resolve().parents[1]
TRAIN = {"num_actor_threads": 2, "actor_device_ids": [0], "local_num_envs": 16, "eval_episodes": 32}


def entry(n, seed, base, model, win=0.6, deck="abc", mult=64):
    p = c.problem_for(seed, TRAIN)
    return {
        "n": n, "id": c.problem_id(deck, seed), "contributor": "t", "date": "2026-11-28T00:00:00Z",
        "deck": deck, "seed": seed, "seed_ranges": [list(r) for r in p.ranges],
        "base_model": base, "model": model * mult, "model_url": "https://github.com/x/y/releases/download/t/m",
        "model_bytes": 10, "iterations": 1, "timesteps": 1, "settings": {},
        "eval": {} if n == 1 else {"games": 100, "win_rate": win},
    }


def chain(*seeds):
    out, prev = [], None
    for i, s in enumerate(seeds):
        model = f"{i + 1:064x}"
        out.append(entry(i + 1, s, prev, model, mult=1))
        prev = model
    return out


class RealSeed(unittest.TestCase):
    def test_matches_cleanba(self):
        # The exact lines from ygo-agent's cleanba.py "seeding" block.
        for seed in (0, 1, 3, 12345, 2**31 - 2):
            random.seed(seed)
            s = random.randint(0, int(1e8))
            random.seed(s)
            self.assertEqual(c.real_seed(seed), random.randint(0, int(1e8)))

    def test_ranges_cover_every_environment(self):
        p = c.problem_for(7, TRAIN)
        base = c.real_seed(7)
        self.assertEqual(p.ranges[0], (base, base + 32))  # 2 threads x 16 envs
        self.assertEqual(p.ranges[1], (base + 100_000, base + 100_000 + 16 + 32))


class NeverTwice(unittest.TestCase):
    def test_valid_chain(self):
        self.assertEqual(c.validate(chain(11, 22, 33)), [])

    def test_same_seed_rejected(self):
        led = chain(11, 22)
        led.append(entry(3, 11, led[-1]["model"], "c", deck="other"))
        self.assertTrue(any("already trained" in e for e in c.validate(led)))

    def test_overlapping_game_seeds_rejected(self):
        led = chain(11)
        clash = entry(2, 99, led[-1]["model"], "b")
        clash["seed_ranges"] = [[led[0]["seed_ranges"][0][0] + 5, led[0]["seed_ranges"][0][0] + 6]]
        self.assertTrue(any("overlap" in e for e in c.validate(led + [clash])))

    def test_must_start_from_latest_model(self):
        led = chain(11, 22)
        led.append(entry(3, 33, led[0]["model"], "c"))  # skips model 2
        errs = c.validate(led, base_count=2)
        self.assertTrue(any("run `contribute` again" in e for e in errs))

    def test_worse_model_rejected(self):
        led = chain(11)
        led.append(entry(2, 22, led[-1]["model"], "b", win=0.4))
        self.assertTrue(any("won only" in e for e in c.validate(led)))

    def test_tampered_id_and_numbering(self):
        led = chain(11, 22)
        led[1]["id"] = "p-000000000000"
        led[1]["n"] = 5
        errs = c.validate(led)
        self.assertTrue(any("id does not match" in e for e in errs))
        self.assertTrue(any("append only" in e for e in errs))

    def test_pick_problem_avoids_everything_used(self):
        led = chain(*range(1, 40))
        rng = random.Random(0)
        for _ in range(200):
            p = c.pick_problem(led, TRAIN, rng)
            self.assertNotIn(p.seed, {e["seed"] for e in led})
            self.assertFalse(p.overlaps(c.used_ranges(led)))

    def test_pick_problem_skips_a_taken_seed(self):
        class Fixed:
            seq = [5, 5, 6]
            def randrange(self, a, b):
                return self.seq.pop(0)
        led = chain(5)
        self.assertEqual(c.pick_problem(led, TRAIN, Fixed()).seed, 6)


class CheckCommand(unittest.TestCase):
    def run_check(self, entries, base):
        with tempfile.TemporaryDirectory() as d:
            new, old = Path(d) / "new.jsonl", Path(d) / "old.jsonl"
            new.write_text("".join(json.dumps(e) + "\n" for e in entries))
            old.write_text("".join(json.dumps(e) + "\n" for e in base))
            return subprocess.run(
                [sys.executable, "-m", "yuginath", "community", "check", str(new), "--base", str(old)],
                cwd=ROOT, capture_output=True, text=True,
            )

    def test_append_one_passes(self):
        led = chain(11, 22)
        self.assertEqual(self.run_check(led, led[:1]).returncode, 0)

    def test_edit_history_fails(self):
        led = chain(11, 22)
        old = json.loads(json.dumps(led[:1]))
        old[0]["contributor"] = "someone else"
        r = self.run_check(led, old)
        self.assertEqual(r.returncode, 1)
        self.assertIn("append-only", r.stdout)

    def test_two_at_once_fails(self):
        led = chain(11, 22, 33)
        r = self.run_check(led, led[:1])
        self.assertIn("one contribution per pull request", r.stdout)


class ModelFile(unittest.TestCase):
    def test_msgpack_header(self):
        with tempfile.TemporaryDirectory() as d:
            good, bad = Path(d) / "a", Path(d) / "b"
            good.write_bytes(b"\x82\xa6params")
            bad.write_bytes(b"PK\x03\x04")
            self.assertTrue(c.looks_like_flax_model(good))
            self.assertFalse(c.looks_like_flax_model(bad))


class BattleSearch(unittest.TestCase):
    def test_opt_in_keeps_results_separate_from_grind_evaluations(self):
        from yuginath.config import load_config

        cfg = load_config(None)
        deck = ROOT / "decks/skystriker.ydk"
        args = (cfg, deck, "a", "a", 8, 123)
        with patch.object(c.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, "win_rate=0.5\n", "")
            plain = c.head_to_head(*args)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[2], "battle.py")
            self.assertNotIn("--search", cmd)
            self.assertEqual(plain, {"games": 8, "win_rate": 0.5, "opponent": "base_model", "seed": 123})

            metrics = {"games": 8, "wins": 4, "win_rate": 0.5, "ci95": [0.22, 0.78]}
            output = "SEARCH_RESULT " + json.dumps(metrics) + "\n"
            run.return_value = subprocess.CompletedProcess([], 0, output, "")
            ev = c.head_to_head(*args, search=True)
            self.assertIn("--search", run.call_args.args[0])
            self.assertEqual(run.call_args.kwargs["env"]["JAX_PLATFORMS"], "cpu")
            self.assertEqual(ev, {**metrics, "opponent": "greedy", "seed": 123})


if __name__ == "__main__":
    unittest.main()
