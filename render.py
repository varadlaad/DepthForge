"""
Streamlit multi-camera real-time brightness deviation dashboard.
"""

from __future__ import annotations

from datetime import datetime
import html
import inspect

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from calculation import BLUR_KSIZE, DS, THRESH, FrameAnalysis, analyze_frame
from capture import (
    CameraSnapshot,
    CameraSource,
    MultiCamManager,
    decode_uploaded_image,
    parse_camera_source,
)

MODE_SERVER = "Server / RTSP / Local Index"
MODE_BROWSER = "Browser Webcam (Cloud Safe)"
LAYOUT_AUTO = "Auto (Smart)"
LAYOUT_OPTIONS = [LAYOUT_AUTO, "1 Column", "2 Columns", "3 Columns"]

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
.status-snapshot {
    color: #3b82f6;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.35);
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


def parse_camera_config(config_text: str) -> tuple[dict[str, CameraSource], list[str]]:
    """Parse 'Cam Name=Index or RTSP URL' lines into a camera mapping and warnings."""
    cameras: dict[str, CameraSource] = {}
    warnings: list[str] = []

    for line_no, raw_line in enumerate(config_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            warnings.append(f"Line {line_no} ignored (expected 'Name=Source'): `{line}`")
            continue

        raw_name, raw_source = line.split("=", 1)
        name = raw_name.strip()
        source_str = raw_source.strip()
        if not name or not source_str:
            warnings.append(f"Line {line_no} ignored (empty name or source): `{line}`")
            continue

        cameras[name] = parse_camera_source(source_str)

    return cameras, warnings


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
    widescreen_split: bool = False,
) -> None:
    """Render metrics, side-by-side Live Feed & Heatmap, and optional 3D surface."""
    _render_card_header(cam_name, status_label, status_kind, source_label)

    peak_dev = float(np.max(np.abs(analysis.diff)))
    h, w = analysis.diff.shape

    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Mean Brightness", f"{analysis.frame_avg:.1f}")
    m_col2.metric(f"Outside ±{thresh:g}", f"{analysis.outside_pct:.1f}%")
    m_col3.metric("Peak |Δ|", f"{peak_dev:.1f}", delta=f"{w}×{h}", delta_color="off")

    if widescreen_split and include_3d and analysis.z_ds is not None:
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

    if include_3d and analysis.z_ds is not None:
        fig = build_surface_figure(analysis, cam_name)
        st.plotly_chart(
            fig,
            key=chart_key,
            config={"displaylogo": False, "responsive": True},
            **_STRETCH_KWARGS,
        )


def render_camera_slot(
    snapshot: CameraSnapshot,
    blur_ksize: int,
    thresh: float,
    ds: int,
    include_3d: bool,
    *,
    widescreen_split: bool = False,
) -> None:
    """Render a single camera tile, handling offline or waiting states gracefully."""
    with st.container(border=True):
        if snapshot.frame is None:
            _render_card_header(
                snapshot.name,
                "WAITING",
                "offline",
                source_label=str(snapshot.source),
            )
            st.info(snapshot.error or f"Waiting for frames from `{snapshot.source}`...")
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
            source_label=str(snapshot.source),
            widescreen_split=widescreen_split,
        )


def _resolve_num_columns(layout_choice: str, cam_count: int) -> int:
    """Determine responsive column count from user preference and camera count."""
    if layout_choice == "1 Column":
        return 1
    if layout_choice == "2 Columns":
        return 2
    if layout_choice == "3 Columns":
        return 3
    return 1 if cam_count <= 1 else 2


def render_server_dashboard(
    manager: MultiCamManager,
    cameras: dict[str, CameraSource],
    blur_ksize: int,
    thresh: float,
    ds: int,
    refresh_sec: float,
    include_3d: bool,
    *,
    layout_choice: str = LAYOUT_AUTO,
    paused: bool = False,
) -> None:
    """Sync active server/RTSP cameras and refresh only the grid fragment."""
    manager.sync(cameras)

    if not cameras:
        st.info("Add at least one camera in the sidebar (`Cam Name=Index or RTSP URL`).")
        return

    run_every = None if paused else refresh_sec

    @st.fragment(run_every=run_every)
    def _live_camera_grid() -> None:
        snapshots = manager.get_all_snapshots()
        cam_items = list(snapshots.values())
        online_count = sum(1 for snap in cam_items if snap.online)
        timestamp_str = datetime.now().strftime("%H:%M:%S")
        state_text = "Paused" if paused else f"Live · {refresh_sec:.1f}s interval"
        st.caption(
            f"Streams Online: **{online_count}/{len(cam_items)}** · {state_text} · "
            f"Updated at `{timestamp_str}`"
        )

        num_cols = _resolve_num_columns(layout_choice, len(cam_items))
        widescreen_split = num_cols == 1

        for start_idx in range(0, len(cam_items), num_cols):
            cols = st.columns(num_cols, gap="medium")
            for col_offset, snapshot in enumerate(cam_items[start_idx : start_idx + num_cols]):
                with cols[col_offset]:
                    render_camera_slot(
                        snapshot=snapshot,
                        blur_ksize=blur_ksize,
                        thresh=thresh,
                        ds=ds,
                        include_3d=include_3d,
                        widescreen_split=widescreen_split,
                    )

    _live_camera_grid()


def render_browser_webcam_mode(
    blur_ksize: int,
    thresh: float,
    ds: int,
    include_3d: bool,
) -> None:
    """Render cloud-safe browser webcam capture and optional image upload analysis."""
    st.info(
        "Browser Webcam mode captures frames directly in your browser—safe for cloud "
        "deployments without server-side camera devices."
    )

    in_col1, in_col2 = st.columns(2, gap="medium")
    with in_col1:
        cam_file = st.camera_input("Capture Browser Webcam Frame")
    with in_col2:
        uploaded_file = st.file_uploader(
            "Or upload a test image",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
        )

    active_buffer = cam_file if cam_file is not None else uploaded_file
    if active_buffer is None:
        st.caption("Take a snapshot or upload an image to inspect brightness deviation.")
        return

    frame_bgr = decode_uploaded_image(active_buffer)
    if frame_bgr is None:
        st.error("Could not decode the captured/uploaded image buffer.")
        return

    analysis = analyze_frame(
        frame_bgr,
        blur_ksize=(blur_ksize, blur_ksize),
        thresh=thresh,
        ds=ds,
        include_3d=include_3d,
    )
    with st.container(border=True):
        render_analysis_card(
            cam_name="Browser Webcam",
            status_label="SNAPSHOT",
            analysis=analysis,
            thresh=thresh,
            include_3d=include_3d,
            chart_key="surface_browser_webcam",
            status_kind="snapshot",
            widescreen_split=True,
        )


def _render_hero_header(
    source_mode: str,
    blur_ksize: int,
    thresh: float,
    ds: int,
    include_3d: bool,
) -> None:
    """Render a compact, responsive dashboard header with active settings chips."""
    mode_chip = "Server / RTSP" if source_mode == MODE_SERVER else "Browser Webcam"
    render_chip = "3D WebGL On" if include_3d else "2D High-FPS"
    st.markdown(
        f"""
        <div class="dashboard-hero">
            <div>
                <h1 class="dashboard-hero-title">Multi-Camera Brightness Deviation Monitor</h1>
                <p class="dashboard-hero-sub">
                    Real-time luminance uniformity, JET deviation heatmap, and WebGL 3D surface telemetry
                </p>
            </div>
            <div class="chip-row">
                <span class="info-chip">Mode: {html.escape(mode_chip)}</span>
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
    """Configure the Streamlit app, render sidebar controls, and mount the active view."""
    st.set_page_config(
        page_title="Multi-Camera Brightness Deviation Monitor",
        page_icon="📷",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    manager = get_camera_manager()

    with st.sidebar:
        st.header("Source & Stream Settings")
        source_mode = st.radio(
            "Input Mode",
            options=[MODE_SERVER, MODE_BROWSER],
            index=0,
        )

        cam_config_text = st.text_area(
            "Cameras (`Cam Name=Index or RTSP URL`, one per line)",
            value="Cam 1=0",
            height=110,
            disabled=(source_mode != MODE_SERVER),
            help="Example:\nCam 1=0\nCam 2=rtsp://user:pass@192.168.1.50:554/stream1",
        )

        layout_choice = st.selectbox(
            "Grid Layout",
            options=LAYOUT_OPTIONS,
            index=0,
            disabled=(source_mode != MODE_SERVER),
            help="Auto uses full width for 1 camera and 2 columns for multiple cameras.",
        )

        st.divider()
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
            disabled=(source_mode != MODE_SERVER),
        )
        include_3d = st.toggle(
            "Enable 3D Surface Rendering",
            value=True,
            help="Turn off for higher FPS when monitoring multiple cameras.",
        )
        paused = st.toggle(
            "Pause Live Refresh",
            value=False,
            disabled=(source_mode != MODE_SERVER),
            help="Freeze auto-refresh to inspect or rotate the 3D surface.",
        )

    _render_hero_header(
        source_mode=source_mode,
        blur_ksize=blur_ksize,
        thresh=thresh,
        ds=ds,
        include_3d=include_3d,
    )

    if source_mode == MODE_SERVER:
        cameras, config_warnings = parse_camera_config(cam_config_text)
        for warning in config_warnings:
            st.sidebar.warning(warning)
        render_server_dashboard(
            manager=manager,
            cameras=cameras,
            blur_ksize=blur_ksize,
            thresh=thresh,
            ds=ds,
            refresh_sec=refresh_sec,
            include_3d=include_3d,
            layout_choice=layout_choice,
            paused=paused,
        )
    else:
        # Release server-side cameras while in browser webcam mode.
        manager.sync({})
        render_browser_webcam_mode(
            blur_ksize=blur_ksize,
            thresh=thresh,
            ds=ds,
            include_3d=include_3d,
        )


if __name__ == "__main__":
    main()
