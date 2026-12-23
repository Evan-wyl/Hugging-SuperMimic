"""Evaluate one checkpoint on bounded groups of NPZ clips, longest first within each group."""

import argparse
import os
import time
from pathlib import Path

import torch

from supermimic.envs.manager_env.mdp.rewards import MAX_STEP_REWARD
from supermimic.envs.manager_env.robots.spec import get_robot
from supermimic.envs.manager_env.tracking_env import TrackingSim, make_sim
from supermimic.utils.eval_rollout import load_eval_policy, make_eval_mdp, rollout, write_result
from supermimic.utils.kinematics import Kinematics
from supermimic.utils.motion import MotionLib, load_npz


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--motion_dir", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--robot")
    parser.add_argument("--encoder", default="reference")
    parser.add_argument("--worlds", type=int, default=8192, help="maximum concurrent simulation worlds")
    parser.add_argument("--group", type=int, default=20000, help="maximum NPZ files loaded together")
    args = parser.parse_args()
    if min(args.group, args.worlds) < 1:
        parser.error("--group and --worlds must be positive")
    root = Path(args.motion_dir)
    files = sorted(str(path) for path in root.rglob("*.npz") if path.is_file())
    if not files:
        parser.error(f"No NPZ clips in {args.motion_dir}")

    os.environ.setdefault("HSM_LAZY_FK", "1")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    device = "cuda:0"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    settings = ck["args"]
    robot = get_robot(args.robot or settings["robot"])
    kin = Kinematics(robot, device)
    started = time.monotonic()
    policy = None
    failed = {}
    return_sum = 0.0
    count = 0
    for start in range(0, len(files), args.group):
        group = files[start:start + args.group]
        motion = MotionLib(group, kin, device, load_npz, lazy_fk_frames=robot.lazy_fk_frames)
        mdp = make_eval_mdp(robot, kin, motion, args.motion_dir, args.ckpt.parent, settings)
        if policy is None:
            policy, reference = load_eval_policy(ck, robot, mdp, motion, settings, args.encoder)

        worlds = min(args.worlds, len(motion.names))
        env = TrackingSim(make_sim(robot), worlds, robot, motion, mdp, device, eval_mode=True, randomize=False)
        order = torch.argsort(motion.clip_len, descending=True)
        for offset in range(0, len(order), worlds):
            clips = order[offset:offset + worlds]
            n = len(clips)
            # Reuse the same simulator for a short final chunk. Only score real slots.
            padded = clips[torch.arange(worlds, device=device) % n] if n < worlds else clips
            returns, steps = rollout(env, [policy], reference, args.encoder, padded, settings["hist"])
            lengths = (motion.clip_len[clips] - 1).float()
            return_sum += (returns[:n] / (lengths * MAX_STEP_REWARD)).sum().item()
            progress = (steps[:n] / lengths).clamp(max=1)
            for index in env.failed_eval[:n].nonzero().flatten().tolist():
                clip = Path(group[clips[index].item()]).relative_to(root).with_suffix("")
                failed[clip.as_posix()] = round(progress[index].item(), 3)
            count += n
            print(f"{count}/{len(files)} clips, {len(failed)} failed", flush=True)
        del env, mdp, motion
        torch.cuda.empty_cache()

    result = {
        "iteration": ck.get("iteration"), "wall_time_h": ck.get("wall_time", 0) / 3600,
        "n_clips": count, "norm_return": return_sum / count, "n_failed": len(failed),
        "fail_rate": len(failed) / count, "failed": failed, "eval_s": time.monotonic() - started,
        "encoder": args.encoder,
    }
    write_result(args.out, result)
    print(f"Completed {count - len(failed)}/{count}, normalized return {result['norm_return']:.6f}")


if __name__ == "__main__":
    main()
