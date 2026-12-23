"""Native playback checks without a display or CUDA."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import torch

from supermimic.play import resolve_viewer
from supermimic.utils.native_viewer import NativeTrackingEnv


class NativeTests(unittest.TestCase):
    def test_backend_selection(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_viewer("auto"), "viser")
            self.assertEqual(resolve_viewer("native"), "native")
            for key in ("DISPLAY", "WAYLAND_DISPLAY"):
                with patch.dict(os.environ, {key: ":1"}):
                    self.assertEqual(resolve_viewer("auto"), "native")
                    self.assertEqual(resolve_viewer("auto", replay=True), "viser")
                    self.assertEqual(resolve_viewer("viser"), "viser")

    def test_native_ghosts_use_post_step_poses(self):
        model = mujoco.MjModel.from_xml_string("""
          <mujoco><worldbody><body><freejoint/>
            <geom type="sphere" size=".1" contype="0" conaffinity="0"/>
          </body></worldbody></mujoco>
        """)
        indexing = SimpleNamespace(free_joint_q_adr=torch.arange(7), joint_q_adr=torch.empty(0, dtype=torch.long))
        live = Mock()
        live.env.sim.mj_model = model
        live.env.robot = SimpleNamespace(indexing=indexing, body_names=[])
        live.env.f = torch.tensor([1])
        live.motion = SimpleNamespace(root_p=torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
                                      root_R=torch.eye(3).repeat(2, 1, 1), q=torch.empty(2, 0))
        live.prediction.state = (torch.tensor([[2., 0., 0.]]), torch.eye(3)[None], None, None, torch.empty(1, 0))
        env = NativeTrackingEnv(live, 0, "reference")
        viz = Mock()
        env.update_visualizers(viz)
        reference, prediction = viz.add_ghost_mesh.call_args_list
        np.testing.assert_allclose(reference.args[0], [1, 0, 0, 1, 0, 0, 0])
        np.testing.assert_allclose(prediction.args[0], [2, 0, 0, 1, 0, 0, 0])
        np.testing.assert_allclose(prediction.kwargs["model"].geom_rgba[0], [.5, .5, .8, .8])
