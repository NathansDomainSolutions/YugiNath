"""Real-engine regression. Build with scripts/build_replay.sh and use external/venv."""
from contextlib import chdir
from importlib.util import find_spec
from pathlib import Path
from sysconfig import get_config_var
import unittest


ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external" / "replay" / ("_ygoreplay" + get_config_var("EXT_SUFFIX"))


@unittest.skipUnless(EXT.is_file() and find_spec("ygoenv"), "requires the built replay and training engines")
class ReplayTest(unittest.TestCase):
    def test_replay_matches_training_and_branch_leaves_parent_untouched(self):
        import numpy as np
        import ygoenv
        from ygoai.utils import init_ygopro
        from yuginath.replay import init_replay, new_from_history

        deck = str(ROOT / "decks/skystriker.ydk")
        codes = str(ROOT / "pools/code_list_tcg.txt")
        with chdir(ROOT / "external/ygo-agent/scripts"):
            name = init_replay("english", deck, codes)
            init_ygopro("YGOPro-v1", "english", deck, codes)
            seed = 314159
            training = ygoenv.make(
                "YGOPro-v1", env_type="gymnasium", seed=seed, play_mode="self",
                num_envs=1, num_threads=1, deck1=name, deck2=name, max_options=24,
                n_history_actions=32, oppo_info=False,
            )
            parent = new_from_history(seed, (name, name))
            obs, info = training.reset()
            for i in range(12):
                action = i % parent.num_options
                obs, _, _, _, info = training.step(np.array([action], dtype=np.int32))
                parent.step(action)

            branch = parent.branch()
            for duel in (parent, branch):
                self.assertEqual(duel.to_play, info["to_play"][0])
                self.assertEqual(duel.num_options, info["num_options"][0])
                self.assertIsNone(duel.obs["mask_"])  # EnvPreprocess(skip_mask=True)
                for key, value in obs.items():
                    if key != "mask_":
                        np.testing.assert_array_equal(duel.obs[key], value)
            branch.step(0)
            np.testing.assert_array_equal(parent.obs["actions_"], obs["actions_"])
            parent.step(0)
            for key in parent.obs:
                np.testing.assert_array_equal(parent.obs[key], branch.obs[key])
            branch.close()
            parent.close()
