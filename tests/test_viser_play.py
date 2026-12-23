"""CPU tests for the evaluate --record playback contract."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from supermimic.utils.viser_sources import Recording


class ReplayTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "record.npz"
        alive = np.ones((3, 4), dtype=bool)
        alive[1:, 3] = False
        np.savez(self.path, names=["walk", "jump"], clip_len=[4, 4],
                 f=np.arange(3)[:, None] + [0, 4, 0, 4], alive=alive,
                 root_p=np.zeros((3, 4, 3)), root_quat=np.tile([1, 0, 0, 0], (3, 4, 1)),
                 q=np.arange(12).reshape(3, 4, 1), ref_root_p=np.zeros((8, 3)),
                 ref_root_R=np.tile(np.eye(3), (8, 1, 1)), ref_q=np.arange(8)[:, None])
        self.source = Recording(self.path, SimpleNamespace(num_joints=1))

    def test_global_reference_indices_and_rewind(self):
        self.source.reset(1)
        self.assertEqual(self.source.seek_limit, 2)
        frame = self.source.frame(2)
        self.assertEqual(frame.status, "End")
        np.testing.assert_equal(frame.poses["Reference"], [0, 0, 0, 1, 0, 0, 0, 6])
        self.assertEqual(frame.poses["Simulation"][-1], 9)
        self.assertEqual(self.source.frame(0).poses["Reference"][-1], 4)

    def test_short_replica(self):
        self.assertEqual(self.source.replicas, 2)
        self.source.reset(1, replica=1)
        self.assertEqual(self.source.length, 1)
        self.assertEqual(self.source.frame(0).status, "Early stop")
        self.assertEqual(self.source.frame(0).poses["Simulation"][-1], 3)

    def test_incompatible_robot(self):
        with self.assertRaisesRegex(ValueError, "robot"):
            Recording(self.path, SimpleNamespace(num_joints=2))


class PredictionTests(unittest.TestCase):
    """A scalar system makes the state and history used by the actor observable."""

    def setUp(self):
        import torch
        from supermimic.utils.viser_prediction import Prediction

        self.env = SimpleNamespace(
            motion=None, f=0, a_prev=torch.tensor([[2.]]), xi=torch.tensor([[8.]]),
            layout=SimpleNamespace(normalize=lambda xi: xi / 4),
            mdp=SimpleNamespace(obs=lambda state, previous, xi, f: state + previous),
        )
        self.model = SimpleNamespace(step=lambda state, action, previous, xi: state + action + previous + xi)
        self.reference = SimpleNamespace(compute=lambda motion, f, state: state)
        self.prediction = Prediction(self.model, 2)

    def advance(self, value):
        import torch

        def policy(hist, goal, encoder):
            self.assertEqual(encoder, "test")
            return hist[:, -1] + goal

        sim = torch.tensor([[float(value)]])
        pose, age = self.prediction.advance(self.env, policy, self.reference, "test", sim, sim.unsqueeze(1))
        return pose.item(), age

    def test_feedback_and_boundary_alignment(self):
        self.assertEqual(self.advance(1), (1, 0))
        # First prediction is 1 + 2 + 2 + 2. Its observation is 7 + 2.
        self.assertEqual(self.advance(100), (7, 1))
        self.assertEqual(self.advance(10), (27, 2))
        self.assertEqual(self.advance(200), (34, 1))

    def test_one_step_and_reset(self):
        self.prediction.horizon = 1
        self.advance(1)
        self.assertEqual(self.advance(10), (7, 1))
        self.assertEqual(self.advance(20), (34, 1))
        self.prediction.reset()
        self.assertEqual(self.advance(5), (5, 0))


class FlatGroundTests(unittest.TestCase):
    def test_grid_matches_tracking_plane(self):
        from unittest.mock import MagicMock

        import mujoco
        from mjlab.scene import Scene as PhysicsScene

        from supermimic.envs.manager_env.robots.spec import get_robot
        from supermimic.envs.manager_env.tracking_env import make_scene_cfg
        from supermimic.utils.viser_viewer import Scene

        robot = get_robot("g1mj")
        model = PhysicsScene(make_scene_cfg(robot, 1), device="cpu").compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        plane, = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        server = MagicMock()
        Scene(server, robot)
        server.scene.add_grid.assert_called_once()
        grid = server.scene.add_grid.call_args.kwargs
        np.testing.assert_allclose(grid["position"], data.geom_xpos[plane])
        np.testing.assert_allclose(data.geom_xmat[plane].reshape(3, 3)[:, 2], [0, 0, 1])
        self.assertEqual(grid["plane"], "xy")
        self.assertTrue(grid["infinite_grid"])
        self.assertGreater(grid["plane_opacity"], 0)
