import unittest

from yuginath.play import Filter


class PlayFilter(unittest.TestCase):
    def test_only_your_seat_is_shown(self):
        f = Filter(0)
        self.assertEqual(f.feed("0 Drew 5 cards:\n"), "Drew 5 cards:")
        self.assertIsNone(f.feed("1 1: Blue-Eyes White Dragon\n"))
        self.assertIsNone(f.feed("Message draw, length 23, dp 1\n"))
        # The AI's choice line lists everything it could do, which reveals its hand.
        self.assertIsNone(f.feed("Player 1 chose \"h1\" in [{spec='h1', act=Set}]\n"))
        self.assertEqual(f.feed("@ Duel over.\n"), "Duel over.")

    def test_second_pick_is_renumbered(self):
        f = Filter(1)
        f.feed("1 Select 1 to 2 cards separated by spaces:")
        shown = f.feed("Player 1 chose \"1\" in [{spec='1'}, {spec='2'}, {spec='3'}]")
        self.assertIn("1: card 2", shown)
        self.assertIn("3: done choosing", shown)
        self.assertIsNone(f.feed("Player 1 chose \"2\" in [{spec='2'}, {spec='3'}, {finish=true}]"))


if __name__ == "__main__":
    unittest.main()
