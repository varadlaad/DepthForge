"""
Streamlit real-time default camera brightness deviation dashboard.
"""

from __future__ import annotations

from datetime import datetime
import html
import inspect

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from calculation import BLUR_KSIZE, DS, THRESH, FrameAnalysis, analyze_frame
from capture import CameraSnapshot, MultiCamManager, parse_camera_source

DEFAULT_CAM_NAME = "Default Camera"
DEFAULT_CAM_SOURCE = parse_camera_source("0")

_USE_WIDTH_STRETCH = inspect.signature(st.image).parameters["width"].default == "content"
_STRETCH_KWARGS = {"width": "stretch"} if _USE_WIDTH_STRETCH else {"use_container_width": True}

_CUSTOM_CSS = """
<style>
/* Tighten main container spacing so feeds stay above the fold */
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 1.5rem;
}

/* Hero header bar */
.dashboard-hero {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.9rem 1.2rem;
    margin-bottom: 1rem;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.14), rgba(16, 185, 129, 0.08));
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.dashboard-hero-title {
    margin: 0;
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.dashboard-hero-sub {
    margin: 0.15rem 0 0 0;
    font-size: 0.86rem;
    opacity: 0.8;
}
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
}
.info-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(148, 163, 184, 0.14);
    border: 1px solid rgba(148, 163, 184, 0.25);
}

/* Camera card header and status badges */
.cam-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.65rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.18);
}
.cam-title-wrap {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.cam-title {
    font-size: 1.08rem;
    font-weight: 700;
    margin: 0;
}
.cam-source {
    font-size: 0.78rem;
    opacity: 0.68;
    font-family: monospace;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.status-live {
    color: #10b981;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.35);
}
.status-stale {
    color: #f59e0b;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.35);
}
.status-offline {
    color: #ef4444;
    background: rgba(239, 68, 68, 0.14);
    border: 1px solid rgba(239, 68, 68, 0.35);
}
.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
    display: inline-block;
}

/* Polished bordered cards & images */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px !important;
    border-color: rgba(148, 163, 184, 0.25) !important;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.06);
}
div[data-testid="stImage"] img {
    border-radius: 10px;
}
div[data-testid="stMetric"] {
    background: rgba(148, 163, 184, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
}
</style>
"""


@st.cache_resource
def get_camera_manager() -> MultiCamManager:
    """Return a singleton MultiCamManager cached across Streamlit reruns."""
    return MultiCamManager()


def build_surface_figure(analysis: FrameAnalysis, cam_name: str) -> go.Figure:
    """Build a WebGL-accelerated Plotly 3D brightness deviation surface."""
    assert analysis.z_ds is not None
    assert analysis.xs is not None
    assert analysis.ys is not None
    assert analysis.zlim is not None

    zlim = analysis.zlim
    fig = go.Figure(
        data=[
            go.Surface(
                x=analysis.xs,
                y=analysis.ys,
                z=analysis.z_ds,
                colorscale="RdBu_r",
                cmin=-zlim,
                cmax=zlim,
                colorbar=dict(
                    title="Diff (norm)",
                    thickness=12,
                    len=0.72,
                    outlinewidth=0,
                ),
                hovertemplate="X: %{x}px<br>Y: %{y}px<br>Norm Diff: %{z:.3f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text="3D Brightness Deviation", font=dict(size=14), x=0.02),
        margin=dict(l=0, r=0, t=34, b=0),
        height=380,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        uirevision=f"{cam_name}_surface",
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(
                title="Width (X px)",
                gridcolor="rgba(148, 163, 184, 0.22)",
                showbackground=False,
            ),
            yaxis=dict(
                title="Height (Y px)",
                autorange="reversed",
                gridcolor="rgba(148, 163, 184, 0.22)",
                showbackground=False,
            ),
            zaxis=dict(
                title="Difference (norm)",
                range=[-zlim, zlim],
                gridcolor="rgba(148, 163, 184, 0.22)",
                showbackground=False,
            ),
            camera=dict(eye=dict(x=0.0, y=0.01, z=-2.2)),
        ),
    )
    return fig


def _render_card_header(
    cam_name: str,
    status_label: str,
    status_kind: str,
    source_label: str | None = None,
) -> None:
    """Render a styled card title bar with a colored live/offline status pill."""
    safe_name = html.escape(cam_name)
    safe_status = html.escape(status_label)
    source_html = (
        f'<span class="cam-source">({html.escape(source_label)})</span>'
        if source_label
        else ""
    )
    st.markdown(
        f"""
        <div class="cam-header">
            <div class="cam-title-wrap">
                <span class="cam-title">{safe_name}</span>
                {source_html}
            </div>
            <span class="status-pill status-{status_kind}">
                <span class="status-dot"></span>{safe_status}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_analysis_card(
    cam_name: str,
    status_label: str,
    analysis: FrameAnalysis,
    thresh: float,
    include_3d: bool,
    chart_key: str,
    *,
    status_kind: str = "live",
    source_label: str | None = None,
) -> None:
    """Render metrics, side-by-side Live Feed & Heatmap, and optional 3D surface."""
    _render_card_header(cam_name, status_label, status_kind, source_label)

    peak_dev = float(np.max(np.abs(analysis.diff)))
    h, w = analysis.diff.shape

    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Mean Brightness", f"{analysis.frame_avg:.1f}")
    m_col2.metric(f"Outside ±{thresh:g}", f"{analysis.outside_pct:.1f}%")
    m_col3.metric("Peak |Δ|", f"{peak_dev:.1f}", delta=f"{w}×{h}", delta_color="off")

    if include_3d and analysis.z_ds is not None:
        left_pane, right_pane = st.columns([1.25, 1.0], gap="medium")
        with left_pane:
            img_col1, img_col2 = st.columns(2, gap="small")
            with img_col1:
                st.image(
                    analysis.annotated_rgb,
                    caption="Live Feed",
                    channels="RGB",
                    **_STRETCH_KWARGS,
                )
            with img_col2:
                st.image(
                    analysis.heatmap_rgb,
                    caption="Deviation Heatmap (JET)",
                    channels="RGB",
                    **_STRETCH_KWARGS,
                )
        with right_pane:
            fig = build_surface_figure(analysis, cam_name)
            st.plotly_chart(
                fig,
                key=chart_key,
                config={"displaylogo": False, "responsive": True},
                **_STRETCH_KWARGS,
            )
        return

    img_col1, img_col2 = st.columns(2, gap="small")
    with img_col1:
        st.image(analysis.annotated_rgb, caption="Live Feed", channels="RGB", **_STRETCH_KWARGS)
    with img_col2:
        st.image(
            analysis.heatmap_rgb,
            caption="Deviation Heatmap (JET)",
            channels="RGB",
            **_STRETCH_KWARGS,
        )


def render_camera_slot(
    snapshot: CameraSnapshot,
    blur_ksize: int,
    thresh: float,
    ds: int,
    include_3d: bool,
) -> None:
    """Render the default camera tile, handling offline or waiting states gracefully."""
    with st.container(border=True):
        if snapshot.frame is None:
            _render_card_header(
                snapshot.name,
                "WAITING",
                "offline",
                source_label=f"Index {snapshot.source}",
            )
            st.info(snapshot.error or f"Waiting for frames from default camera (`{snapshot.source}`)...")
            return

        status = "LIVE" if snapshot.online else "STALE"
        status_kind = "live" if snapshot.online else "stale"
        if not snapshot.online and snapshot.error:
            st.warning(snapshot.error)

        analysis = analyze_frame(
            snapshot.frame,
            blur_ksize=(blur_ksize, blur_ksize),
            thresh=thresh,
            ds=ds,
            include_3d=include_3d,
        )
        render_analysis_card(
            cam_name=snapshot.name,
            status_label=status,
            analysis=analysis,
            thresh=thresh,
            include_3d=include_3d,
            chart_key=f"surface_{snapshot.name}",
            status_kind=status_kind,
            source_label=f"Index {snapshot.source}",
        )


def render_live_dashboard(
    manager: MultiCamManager,
    blur_ksize: int,
    thresh: float,
    ds: int,
    refresh_sec: float,
    include_3d: bool,
    *,
    paused: bool = False,
) -> None:
    """Sync the default camera and refresh the live feed fragment on an interval."""
    manager.sync({DEFAULT_CAM_NAME: DEFAULT_CAM_SOURCE})
    run_every = None if paused else refresh_sec

    @st.fragment(run_every=run_every)
    def _live_camera_view() -> None:
        snapshots = manager.get_all_snapshots()
        snapshot = snapshots.get(DEFAULT_CAM_NAME)
        if snapshot is None:
            st.warning("Default camera stream is initializing...")
            return

        timestamp_str = datetime.now().strftime("%H:%M:%S")
        state_text = "Paused" if paused else f"Live · {refresh_sec:.1f}s interval"
        status_text = "Online" if snapshot.online else "Connecting"
        st.caption(f"Camera: **{status_text}** · {state_text} · Updated at `{timestamp_str}`")

        render_camera_slot(
            snapshot=snapshot,
            blur_ksize=blur_ksize,
            thresh=thresh,
            ds=ds,
            include_3d=include_3d,
        )

    _live_camera_view()


def _render_hero_header(
    blur_ksize: int,
    thresh: float,
    ds: int,
    include_3d: bool,
) -> None:
    """Render a compact, responsive dashboard header with active settings chips."""
    render_chip = "3D WebGL On" if include_3d else "2D High-FPS"
    st.markdown(
        f"""
        <div class="dashboard-hero">
            <div>
                <h1 class="dashboard-hero-title">Real-Time Brightness Deviation Monitor</h1>
                <p class="dashboard-hero-sub">
                    Live luminance uniformity, JET deviation heatmap, and WebGL 3D surface telemetry
                </p>
            </div>
            <div class="chip-row">
                <span class="info-chip">Camera: Default (0)</span>
                <span class="info-chip">Blur: {blur_ksize}×{blur_ksize}</span>
                <span class="info-chip">Thresh: ±{thresh:g}</span>
                <span class="info-chip">DS: {ds}</span>
                <span class="info-chip">{render_chip}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Configure the Streamlit app, render sidebar controls, and mount the live view."""
    st.set_page_config(
        page_title="Real-Time Brightness Deviation Monitor",
        page_icon="📷",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    manager = get_camera_manager()

    with st.sidebar:
        st.header("Processing Parameters")
        blur_ksize = st.slider(
            "Blur Kernel Size (odd)",
            min_value=3,
            max_value=51,
            value=BLUR_KSIZE[0],
            step=2,
        )
        thresh = float(
            st.slider(
                "Deviation Threshold",
                min_value=5,
                max_value=100,
                value=int(THRESH),
                step=1,
            )
        )
        ds = st.slider(
            "3D Downsample (DS)",
            min_value=4,
            max_value=24,
            value=DS,
            step=1,
        )

        st.divider()
        st.header("Performance & Refresh")
        refresh_sec = st.slider(
            "Refresh Interval (s)",
            min_value=0.1,
            max_value=15.0,
            value=0.3,
            step=0.1,
        )
        include_3d = st.toggle(
            "Enable 3D Surface Rendering",
            value=True,
            help="Turn off for higher FPS.",
        )
        paused = st.toggle(
            "Pause Live Refresh",
            value=False,
            help="Freeze auto-refresh to inspect or rotate the 3D surface.",
        )

    _render_hero_header(
        blur_ksize=blur_ksize,
        thresh=thresh,
        ds=ds,
        include_3d=include_3d,
    )

    render_live_dashboard(
        manager=manager,
        blur_ksize=blur_ksize,
        thresh=thresh,
        ds=ds,
        refresh_sec=refresh_sec,
        include_3d=include_3d,
        paused=paused,
    )


if __name__ == "__main__":
    main()
