"""One picture, many masks, side by side."""
from .io import load
from .masks import CENTERED, DEFAULT, MASKS, Reading
from .sheet import sheet, spread

__version__ = "0.1.0"
__all__ = ["CENTERED", "DEFAULT", "MASKS", "Reading", "ask", "load", "sheet", "spread"]


def ask(rgb, masks=None):
    """Run some masks (by default, all but `combined`) on an RGB uint8 picture. Returns {name: Reading}."""
    if getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3 or rgb.dtype != "uint8":
        raise ValueError("expected an RGB uint8 picture; parallax_masks.load(path) gives one")
    if min(rgb.shape[:2]) < 32:
        raise ValueError("the picture must be at least 32 pixels on each side")
    names = list(DEFAULT) if masks is None else [masks] if isinstance(masks, str) else list(masks)
    unknown = [n for n in names if n not in MASKS]
    if unknown:
        raise ValueError(f"no such mask: {', '.join(unknown)}. Choose from {', '.join(MASKS)}")
    return {n: MASKS[n][0](rgb) for n in names}
