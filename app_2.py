"""
Reference OpenCV + Matplotlib 3D surface visualization script (issues fixed).
"""

import cv2
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np

BLUR_KSIZE = (21, 21)
THRESH = 25.0
DS = 8
PLOT_EVERY = 3


def configure_3d_axes(ax3d, zlim: float) -> None:
    """Re-apply labels, limits, and image-coordinate Y inversion after cla()."""
    ax3d.set_xlabel("Width (X px)")
    ax3d.set_ylabel("Height (Y px)")
    ax3d.set_zlabel("Difference (normalized)")
    ax3d.set_title("3D Brightness Deviation")
    ax3d.set_zlim(-zlim, zlim)
    ax3d.invert_yaxis()


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Error: Could not open video.")

    ret, frame = cap.read()
    if not ret or frame is None or frame.size == 0:
        cap.release()
        raise RuntimeError("Error: Could not read initial frame.")

    h, w = frame.shape[:2]

    plt.ion()
    fig3d = plt.figure(figsize=(6, 6))
    ax3d = fig3d.add_subplot(111, projection="3d")
    colorbar = None
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, BLUR_KSIZE, 0).astype(np.float32)

            frame_avg = float(gray.mean())
            diff = gray - frame_avg
            outside_pct = 100.0 * float((np.abs(diff) > THRESH).mean())

            Z_full = diff / 255.0
            Z = Z_full[::DS, ::DS]

            if frame_count % PLOT_EVERY == 0:
                h_ds, w_ds = Z.shape
                xs = np.arange(w_ds) * DS
                ys = np.arange(h_ds) * DS
                X_ds, Y_ds = np.meshgrid(xs, ys)

                zlim = max(0.05, float(np.max(np.abs(Z))))
                norm = colors.Normalize(vmin=-zlim, vmax=zlim)

                ax3d.cla()
                configure_3d_axes(ax3d, zlim)
                surf = ax3d.plot_surface(
                    X_ds, Y_ds, Z, cmap="bwr", norm=norm, linewidth=0, antialiased=False
                )
                if colorbar is None:
                    colorbar = fig3d.colorbar(surf, ax=ax3d, shrink=0.65, pad=0.1)
                else:
                    colorbar.update_normal(surf)

                fig3d.canvas.draw_idle()
                fig3d.canvas.flush_events()

            frame_count += 1

            diff_vis = np.clip((Z_full + 0.5) * 255.0, 0, 255).astype(np.uint8)
            diff_vis_color = cv2.applyColorMap(diff_vis, cv2.COLORMAP_JET)

            overlay = frame.copy()
            cv2.putText(
                overlay,
                f"Mean: {frame_avg:.1f}  Outside +/-{THRESH:g}: {outside_pct:.1f}%",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Video", overlay)
            cv2.imshow("Difference Visualization", diff_vis_color)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        plt.close(fig3d)


if __name__ == "__main__":
    main()
