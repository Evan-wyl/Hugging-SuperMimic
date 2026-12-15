"""Timing shared by training, evaluation, and deployment."""

import math

CONTROL_DT = 0.02


def reference_stride(interval_s: float) -> int:
    """Convert a reference sampling interval to control steps."""
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("dt_future_ref_frames must be positive and finite")
    ratio = interval_s / CONTROL_DT
    if not math.isfinite(ratio):
        raise ValueError("dt_future_ref_frames is too large")
    steps = round(ratio)
    if steps < 1 or not math.isclose(ratio, steps, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"dt_future_ref_frames must be a positive multiple of {CONTROL_DT} s")
    return steps


def reference_window(num_frames: int, stride: int) -> int:
    """Last reference offset when the first sample is one control step ahead."""
    return 1 + (num_frames - 1) * stride
