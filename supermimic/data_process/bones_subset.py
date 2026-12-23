"""Diversity-based BONES-SEED subset (manifests/bones_seed_div10k.txt): cluster 1 s motion windows, pick clips that
fill the clusters evenly. BONES-SEED: https://huggingface.co/datasets/bones-studio/seed (g1.tar.gz, metadata/).

  python -m supermimic.data_process.bones_subset feat   <extracted root (contains g1/csv)> <feat.npz> --meta <seed_metadata_v004.csv or .parquet>
  python -m supermimic.data_process.bones_subset select <feat.npz> <out_list.txt> [--n 10000 --k 16384 --tau 0.5]      (CUDA)

Pool = the non-mirror clips (the mirror of a clip adds no new motion; PartyMimic mirrors in the world model), minus
the clips with the lowest body > 3 cm below the floor or a joint speed > 25 rad/s, at 50 Hz.
Window feature (10 Hz, 1 s, stride 0.5 s): 29 joint angles, root height, gravity in the root frame, root velocity in
the heading frame, yaw rate, so lying, kneeling and standing with the same joint angles are apart.
select: k-means over all pool windows; cluster k gets the target t_k ~ n_k^tau (tau < 1 flattens the common
motions); utility sum_k t_k log(1 + m_k / t_k) over the selected windows m_k (submodular), greedy by gain per cost
(clip seconds + lam). Phase 1 takes clips only from contents not yet in the set (every content_name appears once),
phase 2 is unrestricted until --n clips; --hours bisects lam so that the --n clips also match a total duration.
"""

import argparse
import csv
import json
import os

from multiprocessing import Pool
from pathlib import Path

import numpy as np

from supermimic.data_process.prep_motions import FPS_IN, MOTION_MODELS, load_bones_csv, resample

FPS, FEAT_HZ, WIN, STRIDE = 50.0, 10, 10, 5
# per-frame feature weights: joints (rad), root height (m), gravity in root frame, heading-frame velocity (m/s), yaw rate
W_Q, W_H, W_G, W_V, W_YAW = 1.0, 2.0, 1.0, 0.5, 0.3


def quat_mat(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def windows(qpos):
    """qpos [T, 36] at 50 Hz -> [n_windows, WIN * 37] float32"""
    R = quat_mat(qpos[:, 3:7])
    yaw = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    v = np.gradient(qpos[:, :3], 1 / FPS, axis=0)
    c, s = np.cos(yaw), np.sin(yaw)
    vh = np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)
    g = -R[:, 2, :]  # world -z in the root frame
    f = np.concatenate([W_Q * qpos[:, 7:], W_H * qpos[:, 2:3], W_G * g, W_V * vh,
                        W_YAW * np.gradient(yaw, 1 / FPS)[:, None]], -1)[:: int(FPS // FEAT_HZ)]
    if f.shape[0] < WIN:
        return np.zeros((0, WIN * f.shape[1]), np.float32)
    idx = np.arange(0, f.shape[0] - WIN + 1, STRIDE)[:, None] + np.arange(WIN)
    return f[idx].reshape(len(idx), -1).astype(np.float32)


_MODEL = _JOINT_NAMES = _FPS_IN = None


def _init_feat(model_path, joint_names, fps_in):
    import mujoco

    global _MODEL, _JOINT_NAMES, _FPS_IN
    _MODEL = mujoco.MjModel.from_xml_path(model_path)
    _JOINT_NAMES, _FPS_IN = joint_names, fps_in


def _flags(qpos):
    """lowest body z (m) and max joint speed (rad/s), as the bones10k_f filter"""
    import mujoco

    d = mujoco.MjData(_MODEL)
    zmin = np.inf
    for q in qpos:
        d.qpos[:] = q
        mujoco.mj_kinematics(_MODEL, d)
        zmin = min(zmin, float(d.xpos[1:, 2].min()))
    qd = np.abs(np.gradient(qpos[:, 7:], 1 / FPS, axis=0)).max() if len(qpos) > 1 else 0.0
    return zmin, float(qd)


def _feat_job(path):
    try:
        raw = load_bones_csv(path, _JOINT_NAMES)
        if raw.shape[0] < 2 or not np.isfinite(raw).all():
            return None
        qpos = resample(raw, _FPS_IN, FPS)
        if len(qpos) < 2:
            return None
        return windows(qpos), *_flags(qpos), qpos.shape[0] / FPS
    except (ValueError, OSError) as e:
        print("skip", path, e, flush=True)
        return None


def meta(path):
    cols = ["move_g1_path", "is_mirror", "content_name", "content_type_of_movement"]
    if Path(path).suffix.lower() == ".csv":
        data = {col: [] for col in cols}
        with open(path, newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            missing = set(cols) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"missing metadata columns in {path}: {', '.join(sorted(missing))}")
            for row in reader:
                for col in cols:
                    data[col].append(row[col])
        data["is_mirror"] = [value.strip().lower() in ("true", "1") for value in data["is_mirror"]]
        return data
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("Parquet metadata requires the data extra. Run uv sync --extra data or use CSV metadata.") from exc

    return pq.read_table(path, columns=cols).to_pydict()


def cmd_feat(a):
    m = meta(a.meta)
    g1_paths = m["move_g1_path"]
    candidates = [
        (path, index) for index, path in enumerate(g1_paths) if path
    ]
    extra = {line.strip() for line in Path(a.extra).read_text().splitlines()} if a.extra else set()
    selected = [(path, index) for path, index in candidates if not m["is_mirror"][index] or path in extra]
    if not selected:
        raise SystemExit(f"no candidate CSVs in {a.root}")
    paths, rows = zip(*selected, strict=True)
    model_path, joint_names = MOTION_MODELS[a.robot]
    with Pool(a.workers, initializer=_init_feat, initargs=(model_path, joint_names, a.fps_in)) as pool:
        res = list(pool.imap(_feat_job, [os.path.join(a.root, p) for p in paths], chunksize=8))
    keep = [i for i, r in enumerate(res) if r is not None]
    if not keep:
        raise SystemExit("no readable motion clips")
    X = [res[i][0] for i in keep]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, robot=np.array(a.robot), path=np.array([paths[i] for i in keep]),
             content=np.array([m["content_name"][rows[i]] for i in keep], dtype=str),
             mtype=np.array([m["content_type_of_movement"][rows[i]] for i in keep], dtype=str),
             mirror=np.array([m["is_mirror"][rows[i]] for i in keep], dtype=bool),
             zmin=np.array([res[i][1] for i in keep]), qdmax=np.array([res[i][2] for i in keep]),
             dur=np.array([res[i][3] for i in keep]), nwin=np.array([len(x) for x in X]),
             X=np.concatenate(X).astype(np.float16))
    print("clips", len(keep), "of", len(paths), "windows", sum(len(x) for x in X))


def load_pool(path):
    with np.load(path) as archive:
        F = dict(archive)
    ok = (F["zmin"] > -0.03) & (F["qdmax"] <= 25.0) & (F["nwin"] > 0)
    F["ok"] = ok
    F["start"] = np.concatenate([[0], np.cumsum(F["nwin"])[:-1]])
    return F


def kmeans(X, k, iters, seed=0):
    import torch
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g, device=X.device)[:k]].clone()
    for _ in range(iters):
        lab = assign(X, C)
        S = torch.zeros_like(C).index_add_(0, lab, X)
        n = torch.bincount(lab, minlength=k).float()
        C = torch.where(n[:, None] > 0, S / n.clamp(min=1)[:, None], C)
    return C, assign(X, C)


def assign(X, C, chunk=65536):
    import torch
    out, c2 = [], (C * C).sum(1)
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        out.append(((x * x).sum(1, keepdim=True) - 2 * x @ C.T + c2).argmin(1))
    return torch.cat(out)


def cmd_select(a):
    import torch
    F = load_pool(a.feat)
    pool = F["ok"] & ~F["mirror"]
    clips = np.flatnonzero(pool)
    if not 1 <= a.n <= len(clips):
        raise SystemExit(f"--n must be between 1 and the {len(clips)} eligible clips (got {a.n})")
    if a.k < 1 or a.iters < 1 or a.hours < 0 or (a.hours > 0 and a.bisect < 1):
        raise SystemExit("--k and --iters must be positive, and a duration target requires --bisect > 0")
    if not torch.cuda.is_available():
        raise SystemExit("select requires CUDA")
    print(f"pool {pool.sum()} clips ({F['dur'][pool].sum() / 3600:.1f} h), dropped by the filter "
          f"{(~F['ok'] & ~F['mirror']).sum()}")
    win_clip = np.repeat(np.arange(len(F["nwin"])), F["nwin"])
    wmask = pool[win_clip]
    dev = "cuda"
    X = torch.tensor(F["X"][wmask], dtype=torch.float32, device=dev)
    wc = torch.tensor(np.searchsorted(clips, win_clip[wmask]), device=dev)  # window -> pool clip index
    k = min(a.k, len(X))
    _, lab = kmeans(X, k, a.iters)
    n = torch.bincount(lab, minlength=k).float()
    nw = torch.bincount(wc, minlength=len(clips)).float()
    budget_w = float(nw.mean()) * a.n
    t = n.clamp(min=1) ** a.tau
    t = t / t.sum() * budget_w
    dur = torch.tensor(F["dur"][clips], device=dev, dtype=torch.float32)
    content = F["content"][clips]
    cid = torch.tensor(np.unique(content, return_inverse=True)[1], device=dev)

    def greedy(lam):
        """clip cost = seconds + lam: lam = 0 is gain per second (short clips), large lam is gain per clip"""
        cost = dur + lam
        m = torch.zeros(k, device=dev)
        chosen = torch.zeros(len(clips), dtype=torch.bool, device=dev)
        covered = torch.zeros(int(cid.max()) + 1, dtype=torch.bool, device=dev)
        order = []
        while len(order) < a.n:
            gain_w = t[lab] * torch.log1p(1 / (t[lab] + m[lab]))  # marginal of one more window, t log(1 + m/t)
            score = torch.zeros(len(clips), device=dev).index_add_(0, wc, gain_w) / cost
            phase1 = not bool(covered.all())
            score[chosen | (covered[cid] if phase1 else torch.zeros_like(chosen))] = -1
            i = int(score.argmax())
            chosen[i] = True
            covered[cid[i]] = True
            m.index_add_(0, lab[wc == i], torch.ones(int(nw[i]), device=dev))
            order.append(i)
        return order, float(dur[chosen].sum()) / 3600

    if a.hours > 0:  # bisection on lam so that --n clips last --hours
        lo, hi = -0.95 * float(dur.min()), 4 * float(dur.mean())
        for _ in range(a.bisect):
            lam = (lo + hi) / 2
            order, h = greedy(lam)
            print(f"  lam {lam:6.2f} s -> {h:.2f} h", flush=True)
            lo, hi = (lam, hi) if h < a.hours else (lo, lam)
    else:
        order, h = greedy(float(dur.mean()))
    sel = clips[np.array(order)]
    output = Path(a.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(F["path"][sel]) + "\n", encoding="utf-8")
    print(f"selected {len(sel)} clips, {F['dur'][sel].sum() / 3600:.1f} h, contents {len(set(F['content'][sel]))} "
          f"of {len(set(content))}, movement types {len(set(F['mtype'][sel]))} of {len(set(F['mtype'][clips]))}")


def cmd_md(a):
    names, splits, features = [], [], []
    md = Path(a.md)
    for split in sorted(md.iterdir()):
        if not (split / "motions").is_dir():
            continue
        manifest = split / "manifest.json"
        metadata = json.loads(manifest.read_text()) if manifest.is_file() else {}
        fps = a.fps_in or 1 / metadata.get("timestep", 1 / FPS)
        for path in sorted((split / "motions").rglob("*.npz")):
            with np.load(path) as archive:
                qpos = archive["qpos"].astype(np.float64)
            if len(qpos) < 2:
                continue
            if fps != FPS:
                qpos = resample(qpos, fps, FPS)
            if len(qpos) < 2:
                continue
            names.append(path.name)
            splits.append(split.name)
            features.append(windows(qpos))
    if not any(len(x) for x in features):
        raise ValueError(f"No usable MotionDecode windows under {md}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, robot=np.array("g1mj"), name=np.array(names), split=np.array(splits),
             nwin=np.array([len(x) for x in features]), X=np.concatenate(features).astype(np.float16))
    print("clips", len(names), "windows", sum(len(x) for x in features))


def nn_dist(Q, R, chunk=8192):
    """RMS (per feature dim) distance of each row of Q to its nearest row of R"""
    import torch
    r2, out = (R * R).sum(1), []
    for q in Q.split(chunk):
        q2 = (q * q).sum(1, keepdim=True)
        best = q.new_full((len(q),), float("inf"))
        for r, norm in zip(R.split(chunk), r2.split(chunk)):
            best = torch.minimum(best, (q2 - 2 * q @ r.T + norm).min(1).values)
        out.append(best.clamp(min=0))
    return (torch.cat(out) / Q.shape[1]).sqrt()


def cmd_cover(a):
    import torch
    F = load_pool(a.feat)
    with np.load(a.md) as archive:
        M = dict(archive)
    if "robot" in F and "robot" in M and F["robot"].item() != M["robot"].item():
        raise ValueError("BONES and MotionDecode feature archives use different robots")
    if F["X"].shape[1] != M["X"].shape[1] or not len(M["X"]):
        raise ValueError("BONES and MotionDecode need compatible, nonempty held-out features")
    win_clip = np.repeat(np.arange(len(F["nwin"])), F["nwin"])
    pool_w = np.flatnonzero((F["ok"] & ~F["mirror"])[win_clip])
    if not len(pool_w):
        raise ValueError(f"No eligible BONES windows in {a.feat}")
    if not torch.cuda.is_available():
        raise SystemExit("cover requires CUDA")
    rng = np.random.default_rng(0)
    q_pool = torch.tensor(F["X"][rng.choice(pool_w, min(a.queries, len(pool_w)), replace=False)],
                          dtype=torch.float32, device="cuda")
    # content-balanced queries: every content_name has the same total weight (rare motions count as much as walking)
    _, inv, cnt = np.unique(F["content"][win_clip[pool_w]], return_inverse=True, return_counts=True)
    pw = 1.0 / cnt[inv]
    q_bal = torch.tensor(F["X"][rng.choice(pool_w, min(a.queries, len(pool_w)), replace=False, p=pw / pw.sum())],
                         dtype=torch.float32, device="cuda")
    q_md = torch.tensor(M["X"], dtype=torch.float32, device="cuda")
    md_split = np.repeat(M["split"], M["nwin"])
    pidx = {p: i for i, p in enumerate(F["path"])}
    print(f"{'list':28s}{'clips':>7s}{'h':>6s}{'mirror':>7s}{'contents':>9s}{'types':>6s} | pool NN rms p50/p90 "
          f"| balanced p50/p90 | held-out NN rms mean " + " ".join(f"{s[:5]:>6s}" for s in sorted(set(md_split))))
    for path in a.lists:
        paths = (line.strip() for line in Path(path).read_text().splitlines())
        rows = [pidx[clip] for clip in paths if clip in pidx]
        rows = np.array([r for r in rows if F["ok"][r]])
        if not len(rows):
            raise ValueError(f"No usable BONES clips from {path} in {a.feat}")
        R = torch.tensor(F["X"][np.concatenate([np.arange(F["start"][r], F["start"][r] + F["nwin"][r]) for r in rows])],
                         dtype=torch.float32, device="cuda")
        dp, db, dm = (nn_dist(q, R).cpu().numpy() for q in (q_pool, q_bal, q_md))
        per = " ".join(f"{dm[md_split == s].mean():6.3f}" for s in sorted(set(md_split)))
        print(f"{os.path.basename(path):28s}{len(rows):7d}{F['dur'][rows].sum() / 3600:6.1f}{F['mirror'][rows].mean():7.2f}"
              f"{len(set(F['content'][rows])):9d}{len(set(F['mtype'][rows])):6d} | {np.median(dp):.3f} / "
              f"{np.quantile(dp, 0.9):.3f}        | {np.median(db):.3f} / {np.quantile(db, 0.9):.3f}    "
              f"| {dm.mean():.3f} {per}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a diverse subset of G1 BONES-SEED clips.")
    commands = parser.add_subparsers(dest="cmd", required=True)

    feat = commands.add_parser("feat", help="extract motion windows from CSVs on CPU")
    feat.add_argument("root", help="extracted BONES-SEED root containing g1/csv")
    feat.add_argument("out", help="output feature NPZ")
    feat.add_argument("--robot", choices=sorted(MOTION_MODELS), default="g1mj")
    feat.add_argument("--fps-in", type=float, default=FPS_IN["bones"], help="frame rate of the input CSVs")
    feat.add_argument("--meta", required=True, help="BONES-SEED metadata CSV or Parquet")
    feat.add_argument("--workers", type=int, default=24)
    feat.add_argument("--extra", help="paths to also extract, including mirrored clips")
    feat.set_defaults(run=cmd_feat)

    select = commands.add_parser("select", help="cluster windows on CUDA and write a clip manifest")
    select.add_argument("feat", help="feature NPZ produced by feat")
    select.add_argument("out", help="output list of source paths relative to the extracted root")
    select.add_argument("--n", type=int, default=10000)
    select.add_argument("--k", type=int, default=16384)
    select.add_argument("--tau", type=float, default=0.5)
    select.add_argument("--iters", type=int, default=25)
    select.add_argument("--hours", type=float, default=0.0, help="target duration, or 0 to use the default cost")
    select.add_argument("--bisect", type=int, default=7)
    select.set_defaults(run=cmd_select)

    md = commands.add_parser("md", help="extract held-out MotionDecode window features")
    md.add_argument("out")
    md.add_argument("--md", required=True, help="sim2real datasets/motiondecode directory")
    md.add_argument("--fps-in", type=float, help="override the manifest frame rate (50 Hz if absent)")
    md.set_defaults(run=cmd_md)

    cover = commands.add_parser("cover", help="compare subset coverage on CUDA")
    cover.add_argument("feat")
    cover.add_argument("md")
    cover.add_argument("lists", nargs="+")
    cover.add_argument("--queries", type=int, default=100000)
    cover.set_defaults(run=cmd_cover)

    args = parser.parse_args()
    if args.cmd in ("feat", "md") and args.fps_in is not None and (not np.isfinite(args.fps_in) or args.fps_in <= 0):
        parser.error("--fps-in must be finite and positive")
    if args.cmd == "cover" and args.queries < 1:
        parser.error("--queries must be positive")
    args.run(args)


if __name__ == "__main__":
    main()
