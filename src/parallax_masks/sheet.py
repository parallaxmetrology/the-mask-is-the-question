"""The side-by-side sheet."""
import numpy as np

from .masks import CENTERED, MASKS


def spread(readings):
    """How far apart the centers are: the range of x and of y, as fractions of the picture."""
    c = np.array([r.center for k, r in readings.items() if k in CENTERED and r.center])
    if not len(c):
        return None
    return {"masks": len(c), "x": (float(c[:, 0].min()), float(c[:, 0].max())),
            "y": (float(c[:, 1].min()), float(c[:, 1].max()))}


def sheet(rgb, readings, columns=6):
    """Draw the picture with every center on it, then each mask in its own panel. Returns a matplotlib Figure."""
    from matplotlib.figure import Figure

    h, w = rgb.shape[:2]
    shown = [k for k in MASKS if k in readings and readings[k].field is not None and k != "edge_grid"]
    n = len(shown) + 1
    columns = min(columns, n)
    rows = -(-n // columns)
    fig = Figure(figsize=(columns * 2.7, rows * (2.7 * h / w + 0.55)), layout="constrained")
    axes = np.atleast_1d(fig.subplots(rows, columns)).ravel()
    for ax in axes:
        ax.axis("off")

    axes[0].imshow(rgb)
    for k in shown:
        if k in CENTERED and readings[k].center:
            x, y = readings[k].center
            axes[0].plot(x * w - 0.5, y * h - 0.5, "o", ms=6, mfc="#d9381e", mec="white", mew=1)
    axes[0].set_xlim(-0.5, w - 0.5)
    axes[0].set_ylim(h - 0.5, -0.5)
    axes[0].set_title("the picture, with every center", fontsize=9)

    for ax, k in zip(axes[1:], shown):
        r = readings[k]
        if k == "warm_cool":
            ax.imshow(r.field, cmap="RdBu_r", vmin=-1, vmax=1)
        elif k == "zones":
            ax.imshow(r.field, cmap="gray", vmin=0, vmax=1)
        else:  # dark marks are what the mask kept
            top = np.percentile(r.field, 99.5) or 1.0
            ax.imshow(np.clip(r.field / top, 0, 1) ** 0.7, cmap="gray_r", vmin=0, vmax=1)
        if r.center:
            ax.plot(r.center[0] * w - 0.5, r.center[1] * h - 0.5, "o", ms=7, mfc="#d9381e", mec="white", mew=1.2)
        ax.set_title(f"{k.replace('_', ' ')}\n{MASKS[k][2]}", fontsize=7.5)
    return fig
