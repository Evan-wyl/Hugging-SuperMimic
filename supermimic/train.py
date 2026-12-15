"""Compose a training recipe and run the migrated PartyMimic trainer."""

from __future__ import annotations

import os
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from supermimic.trainers.legacy_arguments import trainer_arguments


@hydra.main(version_base=None, config_path="config", config_name="base")
def main(config: DictConfig) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    args = trainer_arguments(config)
    if OmegaConf.select(config, "sampling.require_motion_prior") and not args.motion_prior:
        raise ValueError("Set sampling.motion_prior to the motion library's prior file")
    uses_cover = args.reset_alloc != "none" or args.start_alloc != "none"
    if uses_cover and args.motion_prior and not Path(args.motion_prior).is_file():
        raise FileNotFoundError(f"Motion prior does not exist: {args.motion_prior}")
    import torch

    device_count = torch.cuda.device_count()
    required = 2 if args.pipeline else 1
    if device_count < required:
        raise RuntimeError(f"This recipe requires {required} CUDA GPU(s), found {device_count}")
    if args.motion_dir is not None and not Path(args.motion_dir).is_dir():
        raise FileNotFoundError(f"Motion directory does not exist: {args.motion_dir}")

    output = Path(args.log_dir)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output / "config.yaml", resolve=True)
    instantiate(config.trainer)(args, config)


if __name__ == "__main__":
    main()
