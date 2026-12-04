import unittest

from tests.test_community import TRAIN, chain  # noqa: F401
from yuginath import community as c


def nexus_entry(n, base, model, games, win=0.55):
    return {
        "kind": "nexus", "n": n, "id": c.nexus_id(games), "contributor": "t", "date": "2026-11-29T00:00:00Z",
        "deck": "abc", "seed": 0, "seed_ranges": [], "games": games, "record": {"won": 1, "lost": 1},
        "base_model": base, "model": model, "model_url": "https://github.com/x/y/releases/download/t/m",
        "model_bytes": 10, "iterations": 4, "timesteps": 100, "settings": {}, "eval": {"games": 256, "win_rate": win},
    }


G1, G2, G3 = ("1" * 64), ("2" * 64), ("3" * 64)


class NexusEntries(unittest.TestCase):
    def test_nexus_entry_after_self_play(self):
        led = chain(11)
        led.append(nexus_entry(2, led[-1]["model"], "e" * 64, [G1, G2]))
        self.assertEqual(c.validate(led), [])

    def test_same_game_never_twice(self):
        led = chain(11)
        led.append(nexus_entry(2, led[-1]["model"], "e" * 64, [G1, G2]))
        led.append(nexus_entry(3, "e" * 64, "f" * 64, [G2, G3]))
        self.assertTrue(any("already learned from" in e for e in c.validate(led)))

    def test_nexus_entries_dont_clash_on_seed_zero(self):
        led = chain(11)
        led.append(nexus_entry(2, led[-1]["model"], "e" * 64, [G1]))
        led.append(nexus_entry(3, "e" * 64, "f" * 64, [G2]))
        self.assertEqual(c.validate(led), [])

    def test_games_must_match_id(self):
        led = chain(11)
        bad = nexus_entry(2, led[-1]["model"], "e" * 64, [G1])
        bad["games"] = [G2]
        self.assertTrue(any("id does not match its games" in e for e in c.validate(led + [bad])))


if __name__ == "__main__":
    unittest.main()
