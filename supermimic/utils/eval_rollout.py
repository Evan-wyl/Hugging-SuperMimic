"""Shared checkpoint and rollout protocol for native tracking evaluation."""

import csv
import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

import supermimic.models.networks as networks
import supermimic.envs.manager_env.mdp.grip as grip
import supermimic.envs.manager_env.mdp.terrain as terrain
from supermimic.envs.manager_env.mdp.events import XiLayout
from supermimic.envs.manager_env.mdp.observations import POLICY_TERMS, ReferenceObservation, validate_policy_layout
from supermimic.envs.manager_env.tracking_mdp import MDP
from supermimic.trainers.entry import build_policy, load_policy_observation_group


@contextmanager
def evaluation_log(path):
    """Serialize updates from the watcher and batch evaluator for the same CSV."""
    header = ["iteration", "train_wall_h", "saved_at", "eval_at", "norm_return", "norm_return_framew", "n_failed", "failed"]
    with open(path, "a+", newline="") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        reader = csv.DictReader(stream)
        writer = csv.writer(stream, lineterminator="\n")
        if reader.fieldnames is None:
            writer.writerow(header)
            stream.flush()
        elif reader.fieldnames != header:
            raise ValueError(f"Unexpected evaluation columns in {path}")
        done = {int(row["iteration"]) for row in reader}
        yield done, writer


def write_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as output:
        try:
            json.dump(result, output, indent=1)
            output.close()
            os.replace(output.name, path)
        finally:
            Path(output.name).unlink(missing_ok=True)


def make_eval_mdp(robot, kin, motion, motion_dir, run_dir, settings):
    motion.set_interface(settings.get("interface", "joint"), robot.tracked_bodies, settings.get("obs_err") or "none")
    terrain.enabled = bool(settings.get("terrain"))
    grip.enabled = bool(settings.get("grip"))
    if terrain.enabled:
        print(f"terrain: {motion.set_terrain(motion_dir)} of {len(motion.names)} clips", flush=True)
    terms = settings.get("observation_terms", {})
    return MDP(
        kin, motion, torch.tensor(robot.default_joint_pos_list(), device=motion.device),
        XiLayout(robot, motion.device).dim, robot.sensing,
        observation_terms=terms, policy_observations=load_policy_observation_group(run_dir, terms.get("policy", POLICY_TERMS)),
    )


def load_eval_policy(ck, robot, mdp, motion, settings, encoder):
    dev = motion.device
    arguments = ck["args"]
    checkpoint_terms = arguments.get("observation_terms", {}).get("policy", POLICY_TERMS)
    run_terms = settings.get("observation_terms", {}).get("policy", POLICY_TERMS)
    if tuple(checkpoint_terms) != tuple(run_terms):
        raise ValueError("Checkpoint policy observation terms differ from the evaluation layout")
    reference = ReferenceObservation.from_args(arguments, "tokenizer", robot.num_joints)
    validate_policy_layout(arguments, mdp.policy_columns, reference)
    if arguments.get("interface", "joint") != motion.interface:
        raise ValueError("Checkpoint and evaluation motion interfaces differ")
    networks.AMP_DTYPE = torch.bfloat16 if arguments.get("amp", "none") == "bf16" else None
    pi = build_policy(arguments, robot, mdp.obs_dim, reference.dim).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    if encoder not in pi.encoders:
        raise ValueError(f"Unknown encoder {encoder!r}. Available encoders are {pi.encoder_names}")

    return pi, reference


@torch.no_grad()
def rollout(env, policies, reference, encoder, clip_of, history_length, record=None):
    """Assign each policy an equal contiguous block of worlds, including its replicas."""
    motion = env.motion
    dev = env.device
    N = env.N
    block = N // len(policies)
    if N != len(clip_of) or N % len(policies):
        raise ValueError("Each policy needs an equal block of worlds")
    ids = torch.arange(N, device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(ids, motion.clip_start[clip_of].clone())
    clip_end = motion.clip_end[clip_of]
    ret = torch.zeros(N, device=dev)
    steps = torch.zeros(N, device=dev)
    hist = None
    traj = {"root_p": [], "root_quat": [], "q": [], "f": [], "alive": []}
    while not bool(env.done_eval.all()):
        S = env.state()
        o = env.observe()
        hist = o.unsqueeze(1).repeat(1, history_length, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        goal = reference.compute(motion, env.f, S)
        if len(policies) == 1:
            a = policies[0](hist, goal, encoder=encoder)
        else:
            actions = []
            for i, policy in enumerate(policies):
                worlds = slice(i * block, (i + 1) * block)
                actions.append(policy(hist[worlds], goal[worlds], encoder=encoder))
            a = torch.cat(actions)
        alive = ~env.done_eval.clone()
        if record:
            from supermimic.utils.rotations import mat_to_quat

            traj["root_p"].append(S[0].cpu()), traj["root_quat"].append(mat_to_quat(S[1]).cpu())
            traj["q"].append(S[4].cpu()), traj["f"].append(env.f.cpu()), traj["alive"].append(alive.cpu())
        out = env.step(a)
        ret += torch.where(alive, out["r"], 0.0)
        steps += alive.float()
        env.f = torch.minimum(env.f, clip_end - 1)  # finished clips keep stepping; keep f+1 in range
    if record:
        np.savez_compressed(record, names=np.array(motion.names), **{k: torch.stack(v).numpy() for k, v in traj.items()},
                            ref_root_p=motion.root_p.cpu().numpy(), ref_root_R=motion.root_R.cpu().numpy(), ref_q=motion.q.cpu().numpy(),
                            clip_start=motion.clip_start.cpu().numpy(), clip_len=motion.clip_len.cpu().numpy())  # fmt: skip
    return ret, steps
