"""Adapt single-world TrackingSim evaluation to mjlab's native viewer."""

import copy
from types import SimpleNamespace

from mjlab.viewer import NativeMujocoViewer, ViewerConfig
import numpy as np
import torch

from supermimic.utils.rotations import mat_to_quat
from supermimic.utils.timing import CONTROL_DT


def ghost_model(model, color):
    ghost = copy.deepcopy(model)
    ghost.geom_rgba[:] = color
    collision = (ghost.geom_contype != 0) | (ghost.geom_conaffinity != 0)
    ghost.geom_rgba[collision, 3] = 0
    return ghost


class NativeTrackingEnv:
    """Expose the live simulator and its debug meshes through mjlab's viewer protocol."""

    step_dt = CONTROL_DT

    def __init__(self, live, clip, encoder):
        self.live = live
        self.clip = clip
        self.encoder = encoder
        env = live.env
        self.sim, self.scene = env.sim, env.scene
        self.num_envs, self.device = env.num_envs, env.device
        camera = ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_ROOT, entity_name="robot",
                              distance=2.8, fovy=55.0, elevation=-5.0, azimuth=120.0)
        if "torso_link" in env.robot.body_names:
            camera.origin_type = ViewerConfig.OriginType.ASSET_BODY
            camera.body_name = "torso_link"
        self.cfg = SimpleNamespace(viewer=camera)
        # TrackingSim has no mjlab reward manager or per-term plots.
        self.reward_manager = SimpleNamespace(get_active_iterable_terms=lambda _: ())
        indexing = env.robot.indexing
        self.qadr = torch.cat((indexing.free_joint_q_adr, indexing.joint_q_adr)).cpu().numpy()
        self.reference_model = ghost_model(self.sim.mj_model, (0.5, 0.7, 0.5, 0.5))
        if live.prediction:
            self.prediction_model = ghost_model(self.sim.mj_model, (0.5, 0.5, 0.8, 0.8))
        self.reset()

    @property
    def unwrapped(self):
        return self

    def reset(self):
        self.live.reset(self.clip, self.encoder)

    def get_observations(self):
        self.state, goal = self.live.observe()
        return goal

    def step(self, action):
        if self.live.prediction:
            self.live.predict(self.state)
        self.live.env.step(action)
        if self.live.env.done_eval.item():
            self.reset()

    def pose(self, position, rotation, joints):
        qpos = self.sim.mj_model.qpos0.copy()
        qpos[self.qadr] = torch.cat((position, mat_to_quat(rotation), joints), dim=-1)[0].cpu().numpy()
        return qpos

    def update_visualizers(self, visualizer):
        motion, f = self.live.motion, self.live.env.f
        reference = self.pose(motion.root_p[f], motion.root_R[f], motion.q[f])
        visualizer.add_ghost_mesh(reference, model=self.reference_model, label="ghost_0")
        prediction = self.live.prediction
        if prediction and prediction.state is not None:
            # Native sync reads the simulator after env.step, so draw the new prediction.
            state = prediction.state
            pose = self.pose(state[0], state[1], state[4])
            if np.isfinite(pose).all():
                visualizer.add_ghost_mesh(pose, model=self.prediction_model, label="wm_prediction")
            else:
                prediction.reset()


def run_native(live, args):
    clip = live.names.index(args.clip) if args.clip else 0
    env = NativeTrackingEnv(live, clip, args.encoder)
    NativeMujocoViewer(env, live.act).run()
