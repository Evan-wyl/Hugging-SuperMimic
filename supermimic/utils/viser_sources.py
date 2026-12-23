"""Single-world live tracking and replay of evaluate --record trajectories."""

from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np


@dataclass
class Frame:
    # Each layer contains a free root (xyz, wxyz) followed by joint angles.
    poses: dict[str, np.ndarray]
    status: str = ""
    score: float | None = None
    prediction_age: int | None = None


def reference_pose(p, rotation, q):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rotation, dtype=np.float64).reshape(9))
    return np.concatenate((p, quat, q))


class Recording:
    encoders = ()
    prediction = None

    def __init__(self, path, robot):
        self.robot = robot
        with np.load(path, allow_pickle=False) as data:
            self.data = dict(data)
        self.names = self.data["names"].astype(str).tolist()
        if not self.names or self.data["q"].shape[-1] != robot.num_joints:
            raise ValueError("Empty recording or wrong --robot for this trajectory")
        worlds = self.data["alive"].shape[1]
        if worlds % len(self.names):
            raise ValueError("Recorded world count must be a multiple of the clip count")
        self.replicas = worlds // len(self.names)

    def reset(self, clip, encoder=None, replica=0):
        self.world = clip + replica * len(self.names)
        self.length = int(self.data["alive"][:, self.world].sum())
        if not self.length:
            raise ValueError("Clip has no recorded frames")
        self.short = self.length < self.data["clip_len"][clip] - 1

    @property
    def seek_limit(self):
        return self.length - 1

    def frame(self, index):
        d, w = self.data, self.world
        f = int(d["f"][index, w])
        sim = np.concatenate([d[key][index, w] for key in ("root_p", "root_quat", "q")])
        ref = reference_pose(d["ref_root_p"][f], d["ref_root_R"][f], d["ref_q"][f])
        status = "Early stop" if self.short else "End"
        return Frame({"Simulation": sim, "Reference": ref}, status if index == self.length - 1 else "")


class Live:
    replicas = 1

    def __init__(self, path, robot_name, motion_dir, encoder, *, horizon=1_000_000, world_model=True):
        import torch
        from supermimic.envs.manager_env.robots.spec import get_robot
        from supermimic.envs.manager_env.tracking_env import TrackingSim, make_sim
        from supermimic.utils.eval_rollout import load_eval_policy, make_eval_mdp
        from supermimic.utils.kinematics import Kinematics
        from supermimic.utils.motion import MotionLib

        if not torch.cuda.is_available():
            raise RuntimeError("Live tracking requires CUDA. Use --traj for CPU replay.")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.manual_seed(0)
        dev = "cuda:0"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        config = Path(path).parent / "args.json"
        settings = json.loads(config.read_text()) if config.exists() else ck["args"]
        robot = get_robot(robot_name or settings.get("robot", "g1mj"))
        if world_model and "wm" in ck:
            # Recreate training context channels, keeping evaluation randomization off.
            from supermimic.envs.manager_env.mdp.events import configured_randomization
            robot = configured_randomization(robot, SimpleNamespace(**ck["args"]))
        self.robot = robot
        directory = motion_dir or robot.motion_dir or settings.get("motion_dir")
        kin = Kinematics(robot, dev)
        self.motion = motion = MotionLib.from_dir(directory, robot, kin, dev)
        self.names = motion.names
        mdp = make_eval_mdp(robot, kin, motion, directory, str(config.parent), settings)
        self.pi, self.reference = load_eval_policy(ck, robot, mdp, motion, settings, encoder)
        self.encoders = self.pi.encoder_names
        self.history_length = ck["args"]["hist"]
        self.env = TrackingSim(make_sim(robot), 1, robot, motion, mdp, dev, eval_mode=True, randomize=False)
        self.ids = torch.arange(1, device=dev)
        self.prediction = None
        if world_model and "wm" in ck:
            from supermimic.utils.viser_prediction import Prediction, load_world_model
            self.prediction = Prediction(load_world_model(ck, robot, self.env), horizon)
        elif world_model:
            print("No wm weights in checkpoint. Showing simulation and reference only.")

    def reset(self, clip, encoder, replica=0):
        env = self.env
        env.done_eval.zero_()
        env.failed_eval.zero_()
        env.reset(self.ids, self.motion.clip_start[clip:clip + 1].clone())
        self.encoder = encoder
        self.hist = None
        self.score = 0.0
        self.length = int(self.motion.clip_len[clip]) - 1
        self.cache = []
        if self.prediction:
            self.prediction.reset()

    @property
    def seek_limit(self):
        return min(len(self.cache), self.length - 1)

    def observe(self):
        import torch

        state = self.env.state()
        obs = self.env.observe().unsqueeze(1)
        self.hist = (obs.repeat(1, self.history_length, 1) if self.hist is None
                     else torch.cat((self.hist[:, 1:], obs), 1))
        return state, self.reference.compute(self.motion, self.env.f, state)

    def act(self, goal):
        return self.pi(self.hist, goal, encoder=self.encoder)

    def predict(self, state):
        return self.prediction.advance(self.env, self.pi, self.reference, self.encoder, state, self.hist)

    def frame(self, index):
        import torch
        from supermimic.envs.manager_env.mdp.rewards import MAX_STEP_REWARD
        from supermimic.utils.rotations import mat_to_quat

        # Seeking backwards only replays cached poses. Resume inference at the frontier.
        with torch.no_grad():
            while len(self.cache) <= index and not self.env.done_eval.item():
                env, motion = self.env, self.motion
                state, goal = self.observe()
                action = self.act(goal)
                sim = torch.cat((state[0], mat_to_quat(state[1]), state[4]), -1)
                ref = torch.cat((motion.root_p[env.f], mat_to_quat(motion.root_R[env.f]), motion.q[env.f]), -1)
                layers = {"Simulation": sim[0], "Reference": ref[0]}
                age = None
                if self.prediction:
                    predicted, age = self.predict(state)
                    layers["World Model"] = torch.cat((predicted[0], mat_to_quat(predicted[1]), predicted[4]), -1)[0]
                poses = dict(zip(layers, torch.stack(list(layers.values())).cpu().numpy()))
                if self.prediction and not np.isfinite(poses["World Model"]).all():
                    self.prediction.reset()
                    del poses["World Model"]
                    age = None
                self.score += env.step(action)["r"].item() / (self.length * MAX_STEP_REWARD)
                status = ""
                if env.done_eval.item():
                    self.length = len(self.cache) + 1
                    status = "Failed" if env.failed_eval.item() else "End"
                self.cache.append(Frame(poses, status, self.score, age))
        return self.cache[min(index, len(self.cache) - 1)]
