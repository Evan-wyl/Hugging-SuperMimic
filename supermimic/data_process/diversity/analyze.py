"""Size and diversity of a training library, with the data-card features (datacard/: heading-invariant 1-s kinematic
windows, PCA embedding, k-means codebook):

* per source: clips, hours, occupied motion clusters and their effective number (exp entropy), reference speed;
* for the cumulative mixes of the sources in the given order: effective clusters and the coverage of every held-out
  test set (share of test windows within tau of a training window, tau = the reference's median cross-source 5-NN
  distance);
* <out>/data.json, and <work>/train_fs.npz, embed2d.npz for figure.py.

    uv run --extra data python -m supermimic.data_process.diversity.analyze <work dir> <out dir> \\
        --source lafan:LAFAN1=data/motions/g1/lafan --source bones:BONES-SEED=data/motions/g1/bones \\
        --source kungfu:KungfuAthlete=data/motions/g1/kungfu \\
        --md <sim2real>/datasets/motiondecode --test Extreme=data/testsets/extreme_g1

Sources are directories of training NPZ clips. Tests can be NPZ directories or any4hdmi datasets
(manifest.json + motions/). --md adds the four G1 MotionDecode splits (Loco, Mani, Dance, Ground).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .datacard.card import fit_reference  # noqa: E402
from .datacard.codebook import occupancy  # noqa: E402
from .datacard.coverage import nn_distances  # noqa: E402
from .datacard.datasets import DatasetSpec, GroupSpec, spec_from_dirs
from .datacard.features import DIFFICULTY_KEYS, build_features  # noqa: E402
from .datacard.robots import ROBOTS

MD_SPLITS = (("Loco", "locomotion"), ("Mani", "manipulation"), ("Dance", "dance"), ("Ground", "ground"))


def parse_source(s: str) -> tuple[str, str, Path]:
    key, path = s.split("=", 1)
    name, _, title = key.partition(":")
    return name, title or name, Path(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("out")
    ap.add_argument("--source", action="append", required=True, help="name[:title]=<dir of training npz>, in mix order")
    ap.add_argument("--md", default=None, help="sim2real datasets/motiondecode")
    ap.add_argument("--test", action="append", default=[], help="name=<NPZ or any4hdmi dataset dir>")
    ap.add_argument("--robot", choices=ROBOTS, default="g1_29dof")
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.md and a.robot != "g1_29dof":
        ap.error("--md expects G1 MotionDecode clips. Pass a retargeted test set with --test.")
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sources = [parse_source(s) for s in a.source]
    groups = []
    for g, _, d in sources:
        if not any(f.is_file() for f in d.rglob("*.npz")):
            ap.error(f"no motion NPZ files in {d}")
        groups.append(GroupSpec(g, motions=str(d)))
    train = build_features(DatasetSpec("train", groups, robot=a.robot), work / "train_fs.npz", workers=a.workers)
    tg = []
    if a.md:
        tg += [GroupSpec(t, files=sorted(str(f) for f in (Path(a.md) / sub).rglob("*.npz")), timestep=1 / 120)
               for t, sub in MD_SPLITS]
    tg.extend(spec_from_dirs("heldout", a.test).groups)
    if not tg:
        ap.error("no test sets: pass --md and/or --test")
    test = build_features(DatasetSpec("heldout", tg, robot=a.robot), work / "test_fs.npz", workers=a.workers)

    ref = fit_reference(train, "train", k=a.k)
    P, Pt = ref.embedding.embed(train), ref.embedding.embed(test)
    lab = ref.codebook.assign(P)
    wg, tcat = train.window_group.astype(str), test.window_group.astype(str)
    stride = train.meta["stride_s"]
    res = {"tau": ref.tau, "k": a.k, "explained_variance": ref.meta["explained_variance"], "sources": {}, "mixes": {}}
    cg = train.clip_group.astype(str)
    for g, title, _ in sources:
        c = cg == g
        occ, _ = occupancy(lab[wg == g], a.k, stride_s=stride)
        res["sources"][g] = {"title": title, "clips": int(c.sum()), "hours": float(train.clip_hours()[c].sum()),
                             "effective_clusters": occ["effective_clusters"],
                             **{f"{k}_median": float(np.median(train.diff[c, j])) for j, k in enumerate(DIFFICULTY_KEYS)},
                             **{f"{k}_p90": float(np.percentile(train.diff[c, j], 90)) for j, k in enumerate(DIFFICULTY_KEYS)}}
    tests = [g.group for g in tg]
    tclip = test.clip
    for i in range(len(sources)):
        keep = [g for g, _, _ in sources[:i + 1]]
        m = np.isin(wg, keep)
        occ, _ = occupancy(lab[m], a.k, stride_s=stride)
        d1 = nn_distances(Pt, P[m], 1)[:, 0]
        cov = {t: float(np.mean(d1[tcat == t] <= ref.tau)) for t in tests}
        res["mixes"]["+".join(keep)] = {"hours": float(train.clip_hours()[np.isin(cg, keep)].sum()),
                                        "clips": int(np.isin(cg, keep).sum()),
                                        "effective_clusters": occ["effective_clusters"],
                                        "occupied_clusters": occ["occupied_clusters"], "coverage": cov,
                                        "d1_median": {t: float(np.median(d1[tcat == t])) for t in tests}}
    res["test_hours"] = {t: float(test.clip_hours()[test.clip_group.astype(str) == t].sum()) for t in tests}
    res["test_clips"] = {t: int(np.sum(test.clip_group.astype(str) == t)) for t in tests}
    json.dump(res, open(out / "data.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    np.savez(work / "embed2d.npz", P=P[:, :2], g=wg, Pt=Pt[:, :2], t=tcat, tclip=tclip)


if __name__ == "__main__":
    main()
