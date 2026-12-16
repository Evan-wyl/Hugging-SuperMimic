"""Export a policy checkpoint to ONNX with one reference motion baked in (BeyondMimic-style deployment layout).

The motion goes through the training preprocessing (resampled to 50 Hz, finite-difference velocities,
goal features of the next K frames), so a training NPZ or a motion the robot loader reads can be baked in.

Inputs:  obs_history (1, H, O)  raw observations, oldest first, checkpoint policy layout:
                                q - q0, qd, root angular velocity (root frame), projected gravity,
                                previous action, reference-relative root orientation (6D)
         time_step   (1, 1)     reference frame at 50 Hz from the start of the motion (float)
Outputs: actions (1, J)         joint targets are q0 + action_scale * actions
         joint_pos, joint_vel (1, J), body_pos_w, body_quat_w (wxyz), body_lin_vel_w, body_ang_vel_w
                                (1, B, .): the reference at time_step (tracked bodies, body 0 = root)
         next_anchor_quat_w (1, 4)  root orientation at time_step + 1: the reference the next
                                observation's relative orientation is taken against
PD gains, default pose, action scale and the observation layout are in the ONNX metadata.

Usage: python -m supermimic.utils.export_onnx --robot g1mj --ckpt logs/<run>/ckpt_003500.pt \
           --motion data/lafan1_g1/dance1_subject2.csv --out logs/<run>/dance1_subject2.onnx
"""

import argparse
import os
import re
import json
from pathlib import Path

import onnx
import torch
from torch import nn

import supermimic.models.networks as networks
from supermimic.envs.manager_env.mdp.observations import POLICY_TERMS, policy_layout
from supermimic.envs.manager_env.robots.spec import RobotSpec, get_robot
from supermimic.models.networks import Policy
from supermimic.utils.eval_rollout import load_eval_policy, make_eval_mdp
from supermimic.utils.kinematics import Kinematics
from supermimic.utils.motion import CONTROL_DT, MotionLib, load_npz
from supermimic.utils.rotations import mat_to_quat

OUTPUTS = ["actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w", "next_anchor_quat_w"]


class PolicyWithMotion(nn.Module):
    def __init__(self, pi: Policy, motion: MotionLib, reference, encoder: str):
        super().__init__()
        self.pi = pi
        f = torch.arange(motion.num_frames)
        self.encoder = encoder
        self.register_buffer("goal", reference.compute(motion, f))
        positions, rotations, velocities, angular_velocities = motion.bodies(f)
        self.register_buffer("q", motion.q)
        self.register_buffer("qd", motion.qd)
        self.register_buffer("body_p", positions)
        self.register_buffer("body_quat", mat_to_quat(rotations))
        self.register_buffer("body_v", velocities)
        self.register_buffer("body_w", angular_velocities)
        self.last = motion.num_frames - 1

    def forward(self, obs_history: torch.Tensor, time_step: torch.Tensor):
        f = time_step.round().long().clamp(0, self.last).reshape(-1)
        f1 = (f + 1).clamp(max=self.last)
        a = self.pi(obs_history, self.goal[f], encoder=self.encoder)
        return a, self.q[f], self.qd[f], self.body_p[f], self.body_quat[f], self.body_v[f], self.body_w[f], self.body_quat[f1, 0]


def pd_gains(robot: RobotSpec) -> tuple[list[float], list[float]]:
    acts = robot.robot_cfg().articulation.actuators
    kp, kd = [], []
    for n in robot.joint_names:
        act = next(a for a in acts if any(re.fullmatch(p, n) for p in a.target_names_expr))
        kp.append(act.stiffness), kd.append(act.damping)
    return kp, kd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot")
    ap.add_argument("--encoder", default="reference")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--motion", type=str, required=True, help="one motion file in the robot's format")
    ap.add_argument("--out", type=str, required=True)
    a = ap.parse_args()

    dev = "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=True)
    settings = ck["args"]
    robot = get_robot(a.robot or settings["robot"])
    if settings.get("interface", "joint") != "joint" or settings.get("grip"):
        ap.error("For sparse5 or grip policies use supermimic.utils.export_deploy_onnx")
    kin = Kinematics(robot, dev)
    loader = load_npz if a.motion.endswith(".npz") else robot.load_motion
    motion = MotionLib([a.motion], kin, dev, loader)
    # The embedded reference contains body states, independent of simulation terrain.
    mdp = make_eval_mdp(robot, kin, motion, Path(a.motion).parent, Path(a.ckpt).parent, dict(settings, terrain=False))
    pi, reference = load_eval_policy(ck, robot, mdp, motion, settings, a.encoder)
    if reference.requires_state:
        ap.error("Baking the reference requires tokenizer terms independent of live robot state")
    networks.AMP_DTYPE = None
    model = PolicyWithMotion(pi, motion, reference, a.encoder).eval()
    Hh = settings["hist"]
    obs = torch.zeros(1, Hh, mdp.obs_dim)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t = torch.zeros(1, 1)
    torch.onnx.export(model, (obs, t), a.out, input_names=["obs_history", "time_step"], output_names=OUTPUTS,
                      opset_version=18, dynamo=False)  # fmt: skip

    kp, kd = pd_gains(robot)
    fmt = lambda xs: ",".join(f"{float(x):.6g}" for x in xs)  # noqa: E731
    observation_names = {
        "joint_position": "joint_pos", "joint_velocity": "joint_vel", "base_angular_velocity": "base_ang_vel",
        "projected_gravity": "projected_gravity", "last_action": "actions",
        "reference_root_orientation": "motion_anchor_ori_b", "keypoint_error": "keypoint_error",
    }
    terms = settings.get("observation_terms", {}).get("policy", POLICY_TERMS)
    active, _ = policy_layout(robot.num_joints, motion.interface, motion.obs_err, tuple(terms))
    meta = {
        "run_path": os.path.abspath(a.ckpt),
        "motion": os.path.splitext(os.path.basename(a.motion))[0],
        "motion_num_frames": str(motion.num_frames),
        "joint_names": ",".join(robot.joint_names),
        "joint_stiffness": fmt(kp),
        "joint_damping": fmt(kd),
        "default_joint_pos": fmt(robot.default_joint_pos_list()),
        "action_scale": fmt(robot.action_scale_list()),
        "command_names": "motion",
        "observation_names": ",".join(observation_names[name] for name in active),
        "observation_history": str(Hh),
        "goal_frames": str(reference.window.count),
        "robot": robot.name,
        "encoder": a.encoder,
        "obs_err": motion.obs_err,
        "policy_terms": json.dumps(terms),
        "control_dt": str(CONTROL_DT),
        "anchor_body_name": robot.tracked_bodies[0],
        "body_names": ",".join(robot.tracked_bodies),
        "anchor_quat_w_init": fmt(model.body_quat[0, 0]),
    }
    m = onnx.load(a.out)
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, a.out)
    print(f"wrote {a.out}: it {ck['iteration']}, motion {meta['motion']} ({motion.num_frames} frames, "
          f"{(motion.num_frames - 1) * CONTROL_DT:.1f} s), obs_history (1, {Hh}, {obs.shape[-1]})")  # fmt: skip

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed: skipped the ONNX vs torch check")
        return
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    err = 0.0
    with torch.no_grad():
        for f in torch.randint(0, motion.num_frames, (64,)).tolist():
            o = pi.obs_norm.mean + pi.obs_norm.std() * torch.randn(1, Hh, obs.shape[-1])
            t = torch.tensor([[float(f)]])
            ref = model(o, t)
            out = sess.run(None, {"obs_history": o.numpy(), "time_step": t.numpy()})
            err = max(err, max((torch.from_numpy(x) - r).abs().max().item() for x, r in zip(out, ref)))
    print(f"ONNX vs torch (fp32), 64 random frames: max abs diff {err:.2e}")


if __name__ == "__main__":
    main()
