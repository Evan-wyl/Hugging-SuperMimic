"""Evaluate groups of checkpoints from one run in a shared simulator."""

import argparse
import json
import time
from pathlib import Path

import torch

from supermimic.envs.manager_env.mdp.rewards import MAX_STEP_REWARD
from supermimic.envs.manager_env.robots.spec import get_robot
from supermimic.envs.manager_env.tracking_env import TrackingSim, make_sim
from supermimic.utils.eval_rollout import evaluation_log, load_eval_policy, make_eval_mdp, rollout, write_result
from supermimic.utils.kinematics import Kinematics
from supermimic.utils.motion import MotionLib


def summarize(motion, returns, failures):
    """Rows are independent replicas, columns are clips in MotionLib order."""
    lengths = motion.clip_len - 1
    normalized = returns / (lengths.float() * MAX_STEP_REWARD)
    frame_weighted = returns.sum(dim=1) / (lengths.sum() * MAX_STEP_REWARD)
    names = motion.names
    result = {
        "norm_return": normalized.mean().item(),
        "norm_return_framew": frame_weighted.mean().item(),
        "n_failed": failures.sum(dim=1).float().mean().item(),
        "failed": [names[i] for i in failures.any(dim=0).nonzero().flatten().tolist()],
        "per_clip": dict(zip(names, normalized.mean(dim=0).round(decimals=4).tolist())),
    }
    if len(returns) > 1:
        failed_names = [[names[i] for i in row.nonzero().flatten().tolist()] for row in failures]
        result["reps"] = [
            {"norm_return": score, "n_failed": len(failed), "failed": failed}
            for score, failed in zip(normalized.mean(dim=1).tolist(), failed_names)
        ]
    return result


@torch.no_grad()
def evaluate_group(env, paths, settings, encoder, reps):
    policies = []
    metadata = []
    for path in paths:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("robot", "hist", "reference_observations", "amp", "obs_err", "terrain", "grip"):
            if ck["args"].get(key) != settings.get(key):
                raise ValueError(f"{path}: {key} differs from the run's evaluation settings")
        policy, reference = load_eval_policy(ck, env.spec, env.mdp, env.motion, settings, encoder)
        policies.append(policy)
        metadata.append((ck["wall_time"], ck["saved_at"]))
        del ck

    count = len(env.motion.names)
    clip_of = torch.arange(env.N, device=env.device) % count
    returns, _ = rollout(env, policies, reference, encoder, clip_of, settings["hist"])
    shape = (len(paths), reps, count)
    return [
        (wall_time, saved_at, summarize(env.motion, scores, failures))
        for (wall_time, saved_at), scores, failures in zip(metadata, returns.view(shape), env.failed_eval.view(shape))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--robot")
    parser.add_argument("--encoder", default="reference")
    parser.add_argument("--group", type=int, default=13, help="checkpoints per simulation")
    parser.add_argument("--reps", type=int, default=1, help="replicas per clip and checkpoint")
    args = parser.parse_args()
    if min(args.group, args.reps) < 1:
        parser.error("--group and --reps must be positive")
    checkpoints = sorted(
        (int(path.stem[5:]), path) for path in args.run_dir.glob("ckpt_*.pt") if path.stem[5:].isdigit()
    )
    if not checkpoints:
        parser.error(f"No numbered checkpoints in {args.run_dir}")
    suffix = "" if args.encoder == "reference" else f"_{args.encoder}"
    if args.reps > 1:
        suffix += f"_r{args.reps}"
    output = args.run_dir / f"eval{suffix}.csv"
    with evaluation_log(output) as (done, _):
        todo = [(it, path) for it, path in checkpoints if it not in done]
    print(f"{len(todo)} checkpoints to evaluate in groups of {args.group}", flush=True)
    if not todo:
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    device = "cuda:0"
    config = args.run_dir / "args.json"
    if config.exists():
        settings = json.loads(config.read_text())
    else:
        settings = torch.load(todo[0][1], map_location="cpu", weights_only=True)["args"]
    robot = get_robot(args.robot or settings["robot"])
    motion_dir = settings.get("motion_dir") or robot.motion_dir
    if not motion_dir:
        parser.error(f"No motion directory recorded for {robot.name}")
    kin = Kinematics(robot, device)
    motion = MotionLib.from_dir(motion_dir, robot, kin, device)
    mdp = make_eval_mdp(robot, kin, motion, motion_dir, args.run_dir, settings)
    identity = {"clips": len(motion.names), "frames": motion.num_frames, "names": motion.names}
    env = None
    for start in range(0, len(todo), args.group):
        group = todo[start:start + args.group]
        worlds = len(motion.names) * len(group) * args.reps
        if env is None or env.N != worlds:
            env = None
            env = TrackingSim(make_sim(robot), worlds, robot, motion, mdp, device, eval_mode=True, randomize=False)
        started = time.monotonic()
        results = evaluate_group(env, [path for _, path in group], settings, args.encoder, args.reps)
        for (iteration, path), (wall_time, saved_at, result) in zip(group, results):
            result["encoder"] = args.encoder
            result["layout"] = {
                "n_worlds": worlds, "group": [it for it, _ in group], "reps": args.reps, "motion": identity,
            }
            with evaluation_log(output) as (done, writer):
                if iteration in done:
                    continue
                write_result(path.with_name(f"{path.stem}_eval{suffix}.json"), result)
                writer.writerow([
                    iteration, f"{wall_time / 3600:.6f}", saved_at, time.strftime("%Y-%m-%d %H:%M:%S"),
                    f"{result['norm_return']:.6f}", f"{result['norm_return_framew']:.6f}",
                    f"{result['n_failed']:g}", "|".join(result["failed"]),
                ])
            print(f"[eval] it {iteration}: normalized return {result['norm_return']:.6f}", flush=True)
        print(f"Group of {len(group)} in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
