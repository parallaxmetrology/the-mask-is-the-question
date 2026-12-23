"""Every mask gives the answer the original Colab notebook gave on the same picture.

Numbers must agree to 1% or 0.002. With the library versions in the reference file they agree far more closely;
older ones round differently where pixels tie at a cut-off.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from parallax_masks import MASKS, load
from parallax_masks.masks import noise

HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / "reference/notebook.json").read_text())["images"]
NAMES = {number: name for name, (_, number, _, _) in MASKS.items()}
SAME = {"rv": "empty", "mu": "top_quarter", "rv_confirmed": "empty", "delta_rv": "empty_vs_edges", "rv_gap": "empty",
        "gap_fraction": "share_of_edges", "theta": "alignment", "centroid_dist": "distance_apart",
        "rv_hema": "cool_empty", "rv_eosi": "warm_empty", "scale_divergence": "scales_apart", "tau": "unevenness",
        "h_asym": "left_right", "v_asym": "top_bottom", "void_ratio": "quiet", "edge_density": "busy",
        "G1": "wander", "G2": "voids", "G3": "curvature", "G4": "directions", "mean_zone": "mean_zone",
        "shadow_mass": "shadow", "midtone_mass": "midtone", "highlight_mass": "highlight", "zone_fractions": "share",
        "diff_energy": "removed_mean", "diff_max": "removed_max"}


def blocks(f, n=8):
    return [[float(c.mean()) for c in np.array_split(r, n, axis=1)] for r in np.array_split(f.astype(float), n)]


@pytest.mark.parametrize("image", REF)
@pytest.mark.parametrize("number", sorted(NAMES))
def test_matches_notebook(image, number):
    rgb, want = load(HERE.parent / image, None), REF[image][str(number)]
    # The notebook ran its smoothing with a contrast of 30 on a 0-1 scale; see docs/CHANGES.md.
    got = noise(rgb, contrast=30.0) if number == 19 else MASKS[NAMES[number]][0](rgb)
    checked = 0
    for theirs, ours in SAME.items():
        if theirs in want:
            np.testing.assert_allclose(got.values[ours], want[theirs], rtol=1e-2, atol=2e-3, err_msg=theirs)
            checked += 1
    if "dx" in want:
        np.testing.assert_allclose(got.center, (0.5 + want["dx"], 0.5 + want["dy"]), atol=2e-3)
        checked += 1
    if "blocks" in want:
        # `combined` is scaled by a few extreme pixels, so rounding in old libraries shifts its whole field a little.
        np.testing.assert_allclose(blocks(got.field), want["blocks"], atol=0.03 if number == 18 else 2e-3)
        checked += 1
    if number == 12:
        for ours, x, y in (("cool_center", "hdx", "hdy"), ("warm_center", "edx", "edy")):
            np.testing.assert_allclose(got.values[ours], (0.5 + want[x], 0.5 + want[y]), atol=2e-3)
    if number == 15:
        np.testing.assert_allclose(np.ravel(got.values["grid"]), want["cell_means"], atol=2e-3)
    if number == 16:
        np.testing.assert_allclose(np.array(got.values["share"]) * 100, want["grad_mass_pct"], atol=0.2)
    if number == 19:
        for ours, theirs in (("before", "m_raw"), ("after", "m_pm")):
            a, b = got.values[ours], want[theirs]  # the notebook rounded these to four places
            np.testing.assert_allclose([*a["center"], a["empty"], a["packing"], a["top_quarter"]],
                                       [0.5 + b["dx"], 0.5 + b["dy"], b["rv"], b["rho_r"], b["mu"]], atol=2e-3)
    assert checked
