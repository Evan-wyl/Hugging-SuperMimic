"""Motion command configuration and reference-frame sampling."""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from supermimic.utils.timing import reference_stride

SPARSE5_FRAME = 9 + 6 + 4 * 9


@dataclass
class TrackingCommandCfg:
    func: Callable
    motion_dir: str | None = None
    interface: str = "joint"
    num_future_frames: int = 10
    dt_future_ref_frames: float = 0.02
    first_future_frame: int = 1
    reset_sampler: dict = field(default_factory=dict)


@dataclass
class CommandsCfg:
    """Command terms for the tracking environment."""

    motion: TrackingCommandCfg


class TrackingCommand:
    """Provide motion-library references for frame indices owned by the environment."""

    def __init__(self, cfg: TrackingCommandCfg, robot, kin, device, obs_err: str):
        self.cfg = cfg
        self.motion = cfg.func(
            motion_dir=cfg.motion_dir, interface=cfg.interface,
            dt_future_ref_frames=cfg.dt_future_ref_frames,
            robot=robot, kin=kin, device=device, obs_err=obs_err,
            first_future_frame=cfg.first_future_frame,
        )

    @staticmethod
    def build_motion(
        motion_dir, interface, dt_future_ref_frames, robot, kin, device, obs_err,
        first_future_frame=1,
    ):
        from supermimic.utils.motion import MotionLib

        motion = MotionLib.from_dir(motion_dir or robot.motion_dir, robot, kin, device)
        motion.set_interface(interface, robot.tracked_bodies, obs_err)
        motion.reference_stride = reference_stride(dt_future_ref_frames)
        motion.reference_start = first_future_frame
        return motion

    @staticmethod
    def sample_reference_frames(motion, frame: torch.Tensor, count: int, stride: int, start: int) -> torch.Tensor:
        """Sample a reference window, clamped to the source clip's final frame."""
        offsets = start + stride * torch.arange(count, device=frame.device)
        end = motion.clip_end[motion.clip_id[frame]]
        return torch.minimum(frame.unsqueeze(-1) + offsets, end.unsqueeze(-1))

    def future_frames(self, frame: torch.Tensor, count: int | None = None) -> torch.Tensor:
        count = self.cfg.num_future_frames if count is None else count
        return self.motion.future_frames(frame, count)

    def ref_state(self, frame: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.motion.ref_state(frame)

    def goal_dim(self, count: int | None = None) -> int:
        count = self.cfg.num_future_frames if count is None else count
        return self.motion.goal_dim(count)

    def goal(self, frame: torch.Tensor, count: int | None = None) -> torch.Tensor:
        count = self.cfg.num_future_frames if count is None else count
        return self.motion.goal(frame, count)

    def goal_from_frames(self, frame: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        return self.motion.goal_from_frames(frame, frames)
