"""parallax-masks picture.jpg"""
import argparse
import json
import sys
from pathlib import Path

from . import CENTERED, MASKS, ask, load, sheet, spread


def main(argv=None):
    p = argparse.ArgumentParser(prog="parallax-masks", description="Ask one picture many questions, side by side.")
    p.add_argument("picture", nargs="?", help="the picture to read")
    p.add_argument("-o", "--out", help="where to save the sheet (default: PICTURE_masks.png in the current folder)")
    p.add_argument("-m", "--mask", action="append", metavar="NAME", help="use only this mask; repeat for more")
    p.add_argument("--size", type=int, default=1024, help="long side in pixels before reading (default 1024)")
    p.add_argument("--json", metavar="FILE", help="also save every number to this file")
    p.add_argument("--list", action="store_true", help="list the masks and stop")
    a = p.parse_args(argv)
    if a.list:
        for k, (_, _, asks, also) in MASKS.items():
            print(f"{k:16} {asks}\n{'':16} Watch for: {also}")
        return 0
    if not a.picture:
        p.error("give it a picture, or use --list")
    if a.size < 32:
        p.error("--size must be at least 32")
    try:
        rgb = load(a.picture, a.size)
        readings = ask(rgb, a.mask)
    except (OSError, ValueError) as e:
        print(f"parallax-masks: {e}", file=sys.stderr)
        return 1

    print(f"{'mask':16} {'across':>7} {'down':>7}   asks")
    for k, r in readings.items():
        x, y = (f"{100 * v:.0f}%" for v in r.center) if r.center else ("-", "-")
        print(f"{k:16} {x:>7} {y:>7}   {MASKS[k][2]}")
    s = spread(readings)
    if s and s["masks"] > 1:
        print(f"\n{s['masks']} masks with a center of their own. They run from {100 * s['x'][0]:.0f}% to "
              f"{100 * s['x'][1]:.0f}% across and {100 * s['y'][0]:.0f}% to {100 * s['y'][1]:.0f}% down.")
    if any(r.field is not None and k != "edge_grid" for k, r in readings.items()):
        out = Path(a.out or f"{Path(a.picture).stem}_masks.png")
        sheet(rgb, readings).savefig(out, dpi=130, facecolor="white")
        print(f"Sheet saved to {out}")
    if a.json:
        data = {"picture": Path(a.picture).name, "size": [rgb.shape[1], rgb.shape[0]], "spread": s,
                "readings": {k: {"center": r.center if k in CENTERED + ["edge_grid"] else None, **r.values}
                             for k, r in readings.items()}}
        Path(a.json).write_text(json.dumps(data, indent=1))
        print(f"Numbers saved to {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
