"""Joint-position action terms for the tracking environment."""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch


@dataclass
class JointPositionActionCfg:
    func: Callable[..., torch.Tensor]
    params: dict = field(default_factory=dict)


@dataclass
class ActionsCfg:
    """Action terms for the tracking environment."""

    joint_position: JointPositionActionCfg


def joint_position_target(
    default_q: torch.Tensor,
    encoder_offset: torch.Tensor,
    action_scale: torch.Tensor | float,
    action: torch.Tensor,
) -> torch.Tensor:
    """Convert a normalized action to the joint-position target sent to the actuator."""
    return default_q + encoder_offset + action_scale * action
