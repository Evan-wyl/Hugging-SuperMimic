"""Checkpoint evaluation (SuperMimic paper Appendix F.1) on all motions of the library.

Each motion plays once from its first frame with friction 1.0, no domain randomization, no
observation or action noise. A motion fails if the rollout triggers the training termination.
Normalized return is the undiscounted reward sum divided by its maximum attainable value.

Run as a watcher: ``python -m supermimic.evaluate --run_dir logs/<run> --watch``.

Robustness: ``--dr_from <robot>`` evaluates under that robot's training randomization and sensing
(``self`` for the evaluated robot's own), still one start per clip from its first frame;
``--repeats n`` runs every clip n times to average the randomness.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=str, default="g1mj", help="robot preset")
parser.add_argument("--run_dir", type=str, required=True)
parser.add_argument("--watch", action="store_true")
parser.add_argument("--ckpt", type=str, default=None, help="evaluate one checkpoint")
parser.add_argument("--record", type=str, default=None, help="save trajectories (npz) for rendering")
parser.add_argument("--motion_dir", type=str, default=None, help="defaults to the robot or training run's motion directory")
parser.add_argument("--encoder", default="reference", help="named reference encoder to evaluate")
parser.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint")
parser.add_argument("--dr_from", type=str, default=None, help="evaluate under this robot's training randomization ('self': own)")
parser.add_argument("--dr_parts", type=str, default="all", choices=["all", "dynamics", "sensing"],
                    help="with --dr_from: take only its simulator randomization or only its sensing")
parser.add_argument("--repeats", type=int, default=1, help="rollouts per clip")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, default=None, help="with --ckpt: write the full result (per-clip values too) here")
args = parser.parse_args()

import dataclasses
import re

import torch

from supermimic.envs.manager_env.tracking_env import TrackingSim, make_sim
from supermimic.utils.kinematics import Kinematics
from supermimic.envs.manager_env.mdp.rewards import MAX_STEP_REWARD
from supermimic.utils.motion import MotionLib
from supermimic.utils.eval_rollout import evaluation_log, load_eval_policy, make_eval_mdp, rollout, write_result
from supermimic.envs.manager_env.robots.spec import RobotSpec, get_robot


def transfer_dr(target: RobotSpec, source: RobotSpec, parts: str = "all") -> RobotSpec:
    """``source``'s randomization and/or sensing on ``target``. PD-gain ranges are given per actuator group,
    so each target group takes the range of the source entry that covers most of its joints."""
    if parts == "sensing":
        return dataclasses.replace(target, sensing=source.sensing)
    if parts == "dynamics":
        return dataclasses.replace(transfer_dr(target, source), sensing=target.sensing)
    if target.name == source.name:
        return target
    src_acts = source.robot_cfg().articulation.actuators
    tgt_acts = target.robot_cfg().articulation.actuators
    joints = lambda act, names: {n for n in names if any(re.fullmatch(p, n) for p in act.target_names_expr)}  # noqa: E731
    entries = [(set().union(*(joints(src_acts[i], source.joint_names) for i in ids)), kp, kd) for ids, kp, kd in source.dr.pd_gain_scale]
    groups: dict[int, list[int]] = {}
    for i, act in enumerate(tgt_acts):
        tj = joints(act, target.joint_names)
        best = max(range(len(entries)), key=lambda e: len(tj & entries[e][0]))
        groups.setdefault(best, []).append(i)
    pd = tuple((tuple(ids), entries[e][1], entries[e][2]) for e, ids in sorted(groups.items()))
    dr = dataclasses.replace(source.dr, pd_gain_scale=pd)
    return dataclasses.replace(target, dr=dr, sensing=source.sensing, com_range=source.com_range)


torch.backends.cuda.matmul.allow_tf32 = True
torch.manual_seed(args.seed)
dev = "cuda:0"
robot = get_robot(args.robot)
if args.dr_from:
    robot = transfer_dr(robot, robot if args.dr_from == "self" else get_robot(args.dr_from), args.dr_parts)
    print("pd_gain_scale on this robot:", robot.dr.pd_gain_scale)
_run_dir = os.path.dirname(args.ckpt) if args.ckpt else args.run_dir
_args_json = os.path.join(_run_dir, "args.json")
if os.path.exists(_args_json):
    _run_args = json.load(open(_args_json))
elif args.ckpt:
    _run_args = torch.load(args.ckpt, map_location="cpu", weights_only=True)["args"]
else:
    _run_args = {}
motion_dir = args.motion_dir or robot.motion_dir or _run_args.get("motion_dir")
if not motion_dir:
    parser.error("no motion directory in the run; set --motion_dir")
kin = Kinematics(robot, dev)
motion = MotionLib.from_dir(motion_dir, robot, kin, dev)
mdp = make_eval_mdp(robot, kin, motion, motion_dir, _run_dir, _run_args)
C = len(motion.names)
N = C * args.repeats
clip_of = torch.arange(N, device=dev) % C


@torch.no_grad()
def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
    pi, reference = load_eval_policy(ck, robot, mdp, motion, _run_args, args.encoder)
    ret, steps = rollout(env, [pi], reference, args.encoder, clip_of, ck["args"]["hist"], record)
    clip_len = motion.clip_len[clip_of]
    norm = ret / ((clip_len - 1).float() * MAX_STEP_REWARD)
    norm_c = norm.view(args.repeats, C).mean(0)
    fail_c = env.failed_eval.view(args.repeats, C).float().mean(0)
    res = {
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / ((clip_len - 1).sum() * MAX_STEP_REWARD)).item(),
        "n_failed": int(env.failed_eval.sum().item()),
        "fail_rate": env.failed_eval.float().mean().item(),
        "failed": [motion.names[i] for i in (fail_c > 0).nonzero().flatten().tolist()],
        "per_clip": {motion.names[i]: round(norm_c[i].item(), 4) for i in range(C)},
        "per_clip_fail_rate": {motion.names[i]: round(fail_c[i].item(), 3) for i in range(C) if fail_c[i] > 0},
        # share of the clip played before the termination (1 if it never terminated)
        "per_clip_progress": dict(zip(motion.names, (steps / (clip_len - 1).float()).clamp(max=1).view(args.repeats, C)
                                      .mean(0).round(decimals=3).tolist())),
    }
    if len(pi.encoders) > 1:
        res["encoder"] = args.encoder
    return res


sim_cfg = make_sim(robot)
env = TrackingSim(sim_cfg, N, robot, motion, mdp, dev, eval_mode=True, randomize=args.dr_from is not None)
encoder_tag = "" if args.encoder == "reference" else f"_{args.encoder}"
if args.ckpt:
    ck = torch.load(args.ckpt, map_location=dev)
    res = evaluate(env, ck, args.record)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("per_clip")}, indent=1))
    if args.out:
        write_result(args.out, res)
    if args.record is None and (args.dr_from or args.repeats > 1):
        tag = f"dr-{args.dr_from or 'none'}{'' if args.dr_parts == 'all' else '-' + args.dr_parts}_x{args.repeats}"
        write_result(args.ckpt.replace(".pt", f"_eval{encoder_tag}_{tag}.json"), res)
    sys.exit(0)
out_csv = os.path.join(args.run_dir, f"eval{encoder_tag}.csv")
while True:
    ckpts = sorted(
        (int(os.path.basename(c)[5:-3]), c)
        for c in glob.glob(os.path.join(args.run_dir, "ckpt_*.pt"))
        if os.path.basename(c)[5:-3].isdigit()
    )[:: args.every]
    with evaluation_log(out_csv) as (done, _):
        todo = [(it, c) for it, c in ckpts if it not in done]
    for it, c in todo:
        ck = torch.load(c, map_location=dev)
        t0 = time.time()
        res = evaluate(env, ck)
        with evaluation_log(out_csv) as (done, writer):
            if it in done:
                continue
            write_result(c.replace(".pt", f"_eval{encoder_tag}.json"), res)
            writer.writerow([
                it, f"{ck['wall_time'] / 3600:.4f}", ck["saved_at"], time.strftime("%Y-%m-%d %H:%M:%S"),
                f"{res['norm_return']:.4f}", f"{res['norm_return_framew']:.4f}", res["n_failed"], "|".join(res["failed"]),
            ])
        print(f"[eval] it {it} ({ck['wall_time'] / 3600:.2f} h): norm return {res['norm_return']:.4f}, failed {res['n_failed']}/{C} ({time.time() - t0:.0f}s)", flush=True)
    if not args.watch:
        break
    time.sleep(60)
