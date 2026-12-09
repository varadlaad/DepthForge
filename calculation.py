"""
Stateless OpenCV + NumPy frame analysis matching the app_2.py baseline math.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

BLUR_KSIZE: tuple[int, int] = (21, 21)
THRESH: float = 25.0
DS: int = 8
PLOT_EVERY: int = 3


@dataclass(frozen=True)
class FrameAnalysis:
    """Processed brightness metrics, 2D visualizations, and optional 3D surface arrays."""

    frame_avg: float
    outside_pct: float
    diff: np.ndarray
    z_full: np.ndarray
    annotated_rgb: np.ndarray
    heatmap_rgb: np.ndarray
    z_ds: np.ndarray | None = None
    xs: np.ndarray | None = None
    ys: np.ndarray | None = None
    zlim: float | None = None


def _normalize_blur_ksize(blur_ksize: tuple[int, int] | int) -> tuple[int, int]:
    """Ensure GaussianBlur kernel dimensions are positive odd integers."""
    if isinstance(blur_ksize, int):
        kx = ky = blur_ksize
    else:
        kx, ky = blur_ksize
    kx = max(1, int(kx) | 1)
    ky = max(1, int(ky) | 1)
    return (kx, ky)


def analyze_frame(
    frame_bgr: np.ndarray,
    blur_ksize: tuple[int, int] | int = BLUR_KSIZE,
    thresh: float = THRESH,
    ds: int = DS,
    include_3d: bool = True,
) -> FrameAnalysis:
    """Compute brightness deviation stats, annotated RGB feed, JET heatmap, and 3D mesh."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame must be a non-empty NumPy array.")
    if ds < 1:
        raise ValueError(f"Downsample factor ds must be >= 1, got {ds}.")

    ksize = _normalize_blur_ksize(blur_ksize)

    if frame_bgr.ndim == 2:
        gray = frame_bgr
        base_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    elif frame_bgr.shape[2] == 4:
        base_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2GRAY)
    else:
        base_bgr = frame_bgr
        gray = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, ksize, 0).astype(np.float32)

    frame_avg = float(blurred.mean())
    diff = blurred - frame_avg
    outside_pct = 100.0 * float((np.abs(diff) > thresh).mean())

    z_full = diff / 255.0

    # Annotated live feed (matching app_2.py overlay text and styling, converted to RGB).
    overlay = base_bgr.copy()
    cv2.putText(
        overlay,
        f"Mean: {frame_avg:.1f}  Outside +/-{thresh:g}: {outside_pct:.1f}%",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    annotated_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    # 2D COLORMAP_JET deviation heatmap (converted to RGB for Streamlit display).
    diff_vis = np.clip((z_full + 0.5) * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(diff_vis, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    z_ds: np.ndarray | None = None
    xs: np.ndarray | None = None
    ys: np.ndarray | None = None
    zlim: float | None = None

    if include_3d:
        z_ds = z_full[::ds, ::ds]
        h_ds, w_ds = z_ds.shape
        xs = np.arange(w_ds) * ds
        ys = np.arange(h_ds) * ds
        zlim = max(0.05, float(np.max(np.abs(z_ds))))

    return FrameAnalysis(
        frame_avg=frame_avg,
        outside_pct=outside_pct,
        diff=diff,
        z_full=z_full,
        annotated_rgb=annotated_rgb,
        heatmap_rgb=heatmap_rgb,
        z_ds=z_ds,
        xs=xs,
        ys=ys,
        zlim=zlim,
    )
