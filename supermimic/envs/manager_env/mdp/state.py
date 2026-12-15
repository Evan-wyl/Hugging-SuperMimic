"""State tensor layout shared by tracking, replay, and imagined rollouts."""

import torch

from supermimic.utils.rotations import mat_to_quat, quat_to_mat


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]
