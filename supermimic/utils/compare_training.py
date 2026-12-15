"""Run an aligned PartyMimic and SuperMimic G1 training comparison."""

import argparse
import csv
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic


CACHE_VARS = (
    "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
    "WARP_CACHE_PATH", "CUDA_CACHE_PATH",
)

# The compact preset keeps the same objectives and reduces the workload for local checks.
COMPACT = {
    "div_k": ("manager_env.commands.motion.reset_sampler.div_k", 0),
    "buffer_steps": ("algo.config.buffer_steps", 128),
    "warmup_steps": ("algo.config.warmup_steps", 16),
    "horizon": ("algo.config.imagination.horizon", 8),
    "utd": ("algo.config.utd", 1.0),
    "wm_hidden": ("algo.config.world_model.params.module_config_dict.layer_config.hidden_dims", [128, 128]),
    "wm_window": ("algo.config.world_model_update.window", 4),
    "wm_batches": ("algo.config.world_model_update.batches", 1),
    "wm_batch": ("algo.config.world_model_update.batch_size", 64),
    "dec_hidden": ("algo.config.actor.backbone.decoders.dyn.params.module_config_dict.layer_config.hidden_dims", [128, 128]),
    "enc_hidden": ("algo.config.actor.backbone.encoders.reference.module_config_dict.layer_config.hidden_dims", [128, 128]),
    "pi_batch": ("algo.config.policy_update.pi_batch", 64),
    "critic_epochs": ("algo.config.critic_update.critic_epochs", 1),
    "critic_minibatches": ("algo.config.critic_update.critic_minibatches", 2),
    "v_gcons_n": ("algo.config.aux_losses.value_gradient_consistency.params.v_gcons_n", 16),
    "kp_steps": ("algo.config.policy_update.kp_steps", 1),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--train-motions", type=Path, required=True)
    parser.add_argument("--heldout-motions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--preset", choices=("default", "compact"), default="default")
    parser.add_argument("--interface", choices=("joint", "sparse5"), default="joint")
    parser.add_argument("--sampling", choices=("default", "cover_with_prior"), default="default")
    parser.add_argument("--motion-prior", type=Path, help="prior built from the training motions")
    parser.add_argument("--pi-batch", type=int, help="override the policy batch size for both trainers")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--ckpt-every", type=int, required=True)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--steady-from", type=int, required=True)
    parser.add_argument("--cache-mode", choices=("isolated", "shared"), default="isolated",
                        help="empty cache per trainer, or inherited caches shared by both trainers")
    parser.add_argument("--supermimic-first", action="store_true")
    parser.add_argument("--target-return", type=float,
                        help="report the first evaluated checkpoint that reaches this normalized return")
    args = parser.parse_args()
    if min(args.num_envs, args.iterations, args.ckpt_every, args.log_every) < 1:
        parser.error("environment, iteration and interval counts must be positive")
    if args.pi_batch is not None and args.pi_batch < 1:
        parser.error("--pi-batch must be positive")
    if args.sampling == "cover_with_prior":
        if args.motion_prior is None or not args.motion_prior.is_file():
            parser.error("--sampling cover_with_prior requires an existing --motion-prior")
        args.motion_prior = args.motion_prior.resolve()
    elif args.motion_prior is not None:
        parser.error("--motion-prior requires --sampling cover_with_prior")
    first_steady_log = (args.steady_from + args.log_every - 1) // args.log_every
    last_log = args.iterations // args.log_every
    if args.steady_from < 1 or first_steady_log >= last_log:
        parser.error("--steady-from must leave at least two logged iterations")
    if args.target_return is not None and not math.isfinite(args.target_return):
        parser.error("--target-return must be finite")
    for key in ("baseline_root", "train_motions", "heldout_motions", "out_dir"):
        setattr(args, key, getattr(args, key).resolve())
    if not (args.baseline_root / "src/partymimic/train.py").is_file():
        parser.error("--baseline-root must contain src/partymimic/train.py")
    return args


def motion_manifest(directory):
    files = sorted(directory.glob("*.npz"))
    if not files:
        raise ValueError(f"No NPZ motions in {directory}")
    entries = []
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        entries.append({"file": path.name, "source": str(path.resolve()), "sha256": digest.hexdigest()})
    return entries


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def commands(args, out):
    legacy = [
        sys.executable, "-m", "partymimic.train", "--robot", "g1mj", "--interface", args.interface,
        "--motion_dir", str(args.train_motions), "--log_dir", str(out / "partymimic"),
    ]
    if args.interface == "sparse5":
        legacy.append("--no-pi_ref_skip")
    migrated = [
        sys.executable, "-m", "supermimic.train", f"exp=tracking/g1_{args.interface}",
        f"manager_env.commands.motion.motion_dir={json.dumps(str(args.train_motions), ensure_ascii=False)}",
        f"run.log_dir={json.dumps(str(out / 'supermimic'), ensure_ascii=False)}",
    ]
    matched = {
        "seed": ("run.seed", args.seed),
        "num_envs": ("num_envs", args.num_envs),
        "iterations": ("run.iterations", args.iterations),
        "ckpt_every": ("run.ckpt_every", args.ckpt_every),
        "log_every": ("run.log_every", args.log_every),
    }
    if args.preset == "compact":
        matched.update(COMPACT)
    if args.pi_batch is not None:
        matched["pi_batch"] = ("algo.config.policy_update.pi_batch", args.pi_batch)
    if args.sampling == "cover_with_prior":
        legacy.extend([
            "--reset_alloc", "lp", "--start_alloc", "lp", "--alloc_lambda", "0.15",
            "--alloc_last", "1", "--cover_win", "100000000", "--motion_prior", str(args.motion_prior),
            "--act_lag", "0,0", "--wrist_frame", "world", "--wrist_std", "0", "--wrist_ori_kernel", "0",
            "--dr_solref", "", "--dr_armature", "", "--dr_damping", "", "--dr_torsion", "",
        ])
        if args.interface == "joint":
            legacy.extend(("--obs_err", "kp"))
        migrated.extend((
            "sampling=cover_with_prior",
            f"sampling.motion_prior={json.dumps(str(args.motion_prior), ensure_ascii=False)}",
        ))
    for key, (config_key, value) in matched.items():
        legacy_value = ",".join(map(str, value)) if isinstance(value, list) else str(value)
        legacy.extend((f"--{key}", legacy_value))
        override = json.dumps(value) if isinstance(value, (str, list)) else value
        migrated.append(f"{config_key}={override}")
    return {"partymimic": legacy, "supermimic": migrated}


def child_env(source, cache):
    env = os.environ.copy()
    env.pop("PM_PROFILE", None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), env.get("PYTHONPATH"))))
    env["PYTHONUNBUFFERED"] = "1"
    if cache is not None:
        for key in CACHE_VARS:
            directory = cache / key.lower()
            directory.mkdir(parents=True)
            env[key] = str(directory)
    return env


def source_version(directory):
    if not shutil.which("git"):
        return None
    revision = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if revision.returncode:
        return None
    status = subprocess.run(
        ["git", "-C", str(directory), "status", "--short"], capture_output=True, text=True, check=True
    )
    return {"commit": revision.stdout.strip(), "worktree_status": status.stdout.splitlines()}


def package_versions():
    versions = {}
    for name in ("torch", "mujoco", "mujoco-warp", "warp-lang", "mjlab", "hydra-core"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def gpu_query(*args):
    if not shutil.which("nvidia-smi"):
        return ""
    try:
        result = subprocess.run(["nvidia-smi", *args], check=False, capture_output=True,
                                text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def run(command, cwd, env, log, sample_gpu=False):
    print(f"Running {log.stem}. Log at {log}", flush=True)
    peak = None
    start = monotonic()
    with log.open("w") as stream, subprocess.Popen(
        command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT
    ) as process:
        try:
            while True:
                try:
                    code = process.wait(timeout=1 if sample_gpu else None)
                    break
                except subprocess.TimeoutExpired:
                    rows = gpu_query("--query-compute-apps=pid,used_gpu_memory",
                                     "--format=csv,noheader,nounits")
                    samples = [
                        int(memory) for pid, _, memory in
                        (line.partition(",") for line in rows.splitlines())
                        if pid.strip() == str(process.pid) and memory.strip().isdigit()
                    ]
                    if samples:
                        peak = max(peak or 0, sum(samples))
        except KeyboardInterrupt:
            process.terminate()
            raise
    if code:
        raise RuntimeError(f"Exit code {code}. See {log}")
    return {"elapsed_s": monotonic() - start, "sampled_peak_gpu_mib": peak}


def training_summary(run_dir, log, steady_from):
    with (run_dir / "train_log.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    start = next(row for row in rows if int(row["iteration"]) >= steady_from)
    end = rows[-1]
    duration = 3600 * (float(end["wall_h"]) - float(start["wall_h"]))
    if duration <= 0:
        raise ValueError(f"No steady interval in {run_dir / 'train_log.csv'}")
    captures = re.findall(r"cuda_graph: captured (.*?) in ([\d.]+) s", log.read_text())
    return {
        "steady_start_iteration": int(start["iteration"]),
        "steady_end_iteration": int(end["iteration"]),
        "steady_start_env_steps": int(start["sim_steps"]),
        "steady_end_env_steps": int(end["sim_steps"]),
        "steady_elapsed_s": duration,
        "steady_env_steps_per_s": (int(end["sim_steps"]) - int(start["sim_steps"])) / duration,
        "graph_captures": [{"stage": stage, "seconds": float(seconds)} for stage, seconds in captures],
    }


def checkpoint_index(run_dir):
    import torch

    index = {}
    for path in [*sorted(run_dir.glob("ckpt_*.pt")), run_dir / "last.pt"]:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        steps = int(checkpoint["sim_steps"])
        index[steps] = {"path": str(path), "iteration": int(checkpoint["iteration"]),
                        "training_s": float(checkpoint["wall_time"])}
    return index


def check_training_args(out):
    left = json.loads((out / "partymimic/args.json").read_text())
    right = json.loads((out / "supermimic/args.json").read_text())
    mismatches = {key: [value, right[key]] for key, value in left.items()
                  if key in right and key != "log_dir" and value != right[key]}
    missing = sorted(left.keys() - right.keys())
    if mismatches or missing:
        write_json(out / "argument_mismatches.json", {"changed": mismatches, "missing": missing})
        raise ValueError(f"Training settings differ. See {out / 'argument_mismatches.json'}")


def evaluate_checkpoint(name, checkpoint, args, root, out, cache):
    """Use the native evaluator for the repository that trained the checkpoint."""
    cwd, source = (args.baseline_root, args.baseline_root / "src") if name == "partymimic" else (root, root)
    command = [sys.executable, "-m", f"{name}.evaluate", "--robot", "g1mj",
               "--run_dir", str(Path(checkpoint["path"]).parent), "--ckpt", checkpoint["path"],
               "--motion_dir", str(args.heldout_motions), "--out", str(out)]
    run(command, cwd, child_env(source, cache), out.with_suffix(".log"))
    return json.loads(out.read_text())


def markdown(report):
    def display(value):
        return "unavailable" if value is None else f"{value:.3f}"

    lines = [
        f"# G1 {report.get('interface', 'joint')} training comparison", "",
        f"Sampling: `{report.get('sampling', 'default')}`", "",
        "| Trainer | End-to-end s | Steady env steps/s | Sampled peak GPU MiB |",
        "|---|---:|---:|---:|",
    ]
    for name, timing in report["training"].items():
        values = (timing["elapsed_s"], timing["steady_env_steps_per_s"], timing["sampled_peak_gpu_mib"])
        lines.append(f"| {name} | " + " | ".join(map(display, values)) + " |")
    lines.extend([
        "", "| Env steps | Trainer | Checkpoint train s | Normalized return | Failed clips |",
        "|---:|---|---:|---:|---:|",
    ])
    for pair in report["aligned_checkpoints"]:
        for name, result in pair["runs"].items():
            metrics = result["metrics"]
            lines.append(
                f"| {pair['env_steps']} | {name} | {result['training_s']:.2f} | "
                f"{metrics['norm_return']:.6f} | {metrics['n_failed']} |"
            )
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.out_dir
    train = motion_manifest(args.train_motions)
    heldout = motion_manifest(args.heldout_motions)
    if {entry["sha256"] for entry in train} & {entry["sha256"] for entry in heldout}:
        raise ValueError("The training and holdout sets contain identical files")
    out.mkdir(parents=True)
    cmds = commands(args, out)
    order = ["partymimic", "supermimic"]
    if args.supermimic_first:
        order.reverse()
    gpu = gpu_query("--query-gpu=index,name,uuid,driver_version,memory.total",
                    "--format=csv,noheader,nounits")
    write_json(out / "manifest.json", {
        "settings": {key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items()},
        "commands": cmds, "order": order, "supermimic_root": str(root),
        "train_motions": train, "heldout_motions": heldout,
        "gpu_inventory": gpu.splitlines(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cache_environment": {key: os.environ.get(key) for key in CACHE_VARS},
        "python": sys.version,
        "packages": package_versions(),
        "sources": {"partymimic": source_version(args.baseline_root), "supermimic": source_version(root)},
    })

    report = {
        "interface": args.interface,
        "sampling": args.sampling,
        "training": {},
        "aligned_checkpoints": [],
    }
    for name in order:
        cwd, source = (args.baseline_root, args.baseline_root / "src") if name == "partymimic" else (root, root)
        cache = out / "cache" / name if args.cache_mode == "isolated" else None
        log = out / f"{name}.log"
        timing = run(cmds[name], cwd, child_env(source, cache), log, sample_gpu=True)
        report["training"][name] = {**timing, **training_summary(out / name, log, args.steady_from)}
        write_json(out / "report.json", report)

    check_training_args(out)
    indices = {name: checkpoint_index(out / name) for name in order}
    aligned_steps = sorted(indices["partymimic"].keys() & indices["supermimic"].keys())
    for name, checkpoints in indices.items():
        final = checkpoints[max(checkpoints)]
        if final["iteration"] != args.iterations or Path(final["path"]).name != "last.pt":
            raise ValueError(f"{name} did not save a final checkpoint at iteration {args.iterations}")
    if indices["partymimic"].keys() != indices["supermimic"].keys():
        raise ValueError("The two trainers saved checkpoints at different cumulative environment steps")
    for key in ("steady_start_env_steps", "steady_end_env_steps"):
        if report["training"]["partymimic"][key] != report["training"]["supermimic"][key]:
            raise ValueError("The two trainers used different environment-step intervals to measure throughput")
    for steps in aligned_steps:
        entries = {name: indices[name][steps] for name in order}
        for name, entry in entries.items():
            cache = out / "cache" / name if args.cache_mode == "isolated" else None
            entry["metrics"] = evaluate_checkpoint(name, entry, args, root, out / f"eval_{steps}_{name}.json", cache)
        report["aligned_checkpoints"].append({"env_steps": steps, "runs": entries})
        write_json(out / "report.json", report)
    if args.target_return is not None:
        report["target_return"] = args.target_return
        report["first_checkpoint_reaching_target"] = {
            name: next((
                {"env_steps": pair["env_steps"], "training_s": pair["runs"][name]["training_s"]}
                for pair in report["aligned_checkpoints"]
                if pair["runs"][name]["metrics"]["norm_return"] >= args.target_return
            ), None) for name in order
        }
    write_json(out / "report.json", report)
    (out / "report.md").write_text(markdown(report))
    print(f"Comparison at {out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
