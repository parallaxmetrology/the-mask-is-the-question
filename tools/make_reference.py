"""Record what the original Colab notebook answers, so the package can be tested against it.

    python tools/make_reference.py path/to/VTL_Parallax_Masks_updated_5_21.ipynb [folder for full fields]

Each mask cell is run unedited; only Colab's upload step is replaced. The notebook is not part of this repository.
"""
import json
import os
import re
import sys
import tempfile
import types
import warnings
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
IMAGES = ["tests/reference/scene.png", "tests/reference/odd_size.png", "examples/milkmaid.jpg"]
FIELD = {**{k: "field_n" for k in (2, 3, 4, 5, 6, 7)}, 1: "gmag_n", 9: "lcr_n", 10: "gap_n", 11: "gmag_masked",
         13: "dog_combined_n", 14: "sal_n", 15: "bright_mask", 16: "grad_mag_n", 18: "composite", 19: "diff_n"}
VALUES = {1: "rv mu", 2: "rv mu", 3: "rv mu", 4: "rv_confirmed rv_baseline delta_rv mu", 5: "rv mu", 6: "rv mu beta",
          7: "rv mu", 8: "mean_zone shadow_mass midtone_mass highlight_mass zone_fractions", 9: "rv mu",
          10: "rv_gap rv_canny gap_fraction", 11: "theta", 12: "hdx hdy edx edy centroid_dist rv_hema rv_eosi",
          13: "rv mu scale_divergence fdx fdy cdx cdy", 14: "rv mu", 15: "tau cell_means",
          16: "center_pct h_asym v_asym asym grad_mass_pct void_ratio edge_density", 17: "G1 G2 G3 G4",
          18: "hot_ratio", 19: "diff_energy diff_max m_raw m_pm"}


def plain(v):
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    return np.asarray(v, dtype=float).tolist()


def blocks(field, n=8):
    """Mean of the field in an n x n grid: small enough to store, detailed enough to catch a changed mask."""
    f = np.asarray(field, float)
    return [[float(c.mean()) for c in np.array_split(r, n, axis=1)] for r in np.array_split(f, n)]


def main(notebook, full=None):
    cells = ["".join(c["source"]) for c in json.load(open(notebook))["cells"] if c["cell_type"] == "code"]
    cells = {int(re.search(r"# MASK (\d+)", s).group(1)): s for s in cells if "# MASK" in s}
    google, colab = types.ModuleType("google"), types.ModuleType("google.colab")
    upload = {}
    colab.files = types.SimpleNamespace(upload=lambda: upload, download=lambda *a: None)
    google.colab = colab
    sys.modules.update({"google": google, "google.colab": colab})
    out, home = {}, os.getcwd()
    os.chdir(tempfile.mkdtemp())
    for name in IMAGES:
        upload.clear()
        upload[str(REPO / name)] = b""
        out[name] = {}
        for k, src in sorted(cells.items()):
            ns, so = {"__name__": "nb"}, sys.stdout
            sys.stdout = open(os.devnull, "w")
            try:
                exec(compile(src, f"mask{k}", "exec"), ns)
            finally:
                sys.stdout = so
                plt.close("all")
            r = {v: plain(ns[v]) for v in VALUES[k].split()}
            if k not in (8, 12, 17, 19):
                r["dx"], r["dy"] = float(ns["dx"]), float(ns["dy"])
            if k in FIELD:
                r["blocks"] = blocks(ns[FIELD[k]])
                if full:
                    np.save(Path(home) / full / f"{Path(name).stem}_{k:02d}.npy", ns[FIELD[k]])
            out[name][str(k)] = r
        print(name, "done")
    versions = {m.__name__: m.__version__ for m in (np, cv2)}
    (REPO / "tests/reference/notebook.json").write_text(json.dumps({"versions": versions, "images": out}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
