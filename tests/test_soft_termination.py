"""CPU regression checks for imagined termination in tracking recipes."""
from pathlib import Path
from types import SimpleNamespace
import unittest

from hydra import compose, initialize_config_dir
import torch

from supermimic.envs.manager_env.mdp import terminations
from supermimic.envs.manager_env.mdp.rewards import RewardCfg
from supermimic.trainers.legacy_arguments import trainer_arguments


def recipe(experiment, *overrides):
    directory = Path(__file__).resolve().parents[1] / "supermimic/config"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        return compose(config_name="base", overrides=[f"exp=tracking/{experiment}", *overrides])


def mdp(**settings):
    return SimpleNamespace(cfg=RewardCfg(**settings), motion=None, termination_functions={
        "root_height": lambda motion, errors, frame: errors[0],
        "root_tilt": lambda motion, errors, frame: errors[1],
    })


class SoftTermination(unittest.TestCase):
    def test_tracking_recipes_and_legacy_defaults(self):
        for experiment in ("g1_joint", "g1_sparse5", "rp1_joint", "rp1h_sparse5"):
            with self.subTest(experiment=experiment):
                cfg = recipe(experiment, "manager_env.terminations.root_height.params.term_height_soft_width=0.03")
                args = trainer_arguments(cfg)
                self.assertEqual(args.soft_termination_mode, "independent")
                self.assertEqual(args.term_height_soft_width, 0.03)
                del cfg.manager_env.terminations.soft
                self.assertEqual(vars(trainer_arguments(cfg)), vars(args))
                args = trainer_arguments(recipe(experiment, "manager_env/terminations/soft=normalized_max",
                                                "manager_env.terminations.soft.termination_softness=0.1"))
                self.assertEqual(args.soft_termination_mode, "normalized_max")
                self.assertEqual(args.termination_softness, 0.1)

    def test_default_probability_and_hard_thresholds(self):
        z = torch.tensor([0.2, 0.25, 0.26, 0.1])
        tilt = torch.tensor([0.72, 0.8, 0.1, 0.9])
        original = 1 - (1 - ((z - 0.25) / 0.02).sigmoid()) * (1 - ((tilt - 0.8) / 0.04).sigmoid())
        normalized = ((torch.maximum(z / 0.25, tilt / 0.8) - 1) / 0.05).sigmoid()
        for model, expected in [(mdp(), original), (mdp(soft_termination_mode="normalized_max"), normalized)]:
            torch.testing.assert_close(terminations.soft_termination(model, (z, tilt), None), expected, rtol=0, atol=0)
            torch.testing.assert_close(terminations.termination(model, (z, tilt), None),
                                       torch.tensor([False, False, True, True]))

    def test_gradient_uses_dominant_normalized_error(self):
        model = mdp(soft_termination_mode="normalized_max", term_height=0.5, term_tilt=1.0, termination_softness=0.1)
        z = torch.tensor([0.5, 0.3], requires_grad=True)
        tilt = torch.tensor([0.6, 1.0], requires_grad=True)
        terminations.soft_termination(model, (z, tilt), None).sum().backward()
        torch.testing.assert_close(z.grad, torch.tensor([5., 0.]))
        torch.testing.assert_close(tilt.grad, torch.tensor([0., 2.5]))

    def test_invalid_normalization(self):
        for field in ("soft.termination_softness", "root_height.params.term_height", "root_tilt.params.term_tilt"):
            with self.subTest(field=field):
                cfg = recipe("g1_joint", "manager_env/terminations/soft=normalized_max",
                             f"manager_env.terminations.{field}=0")
                with self.assertRaisesRegex(ValueError, field.split(".")[-1]):
                    trainer_arguments(cfg)
