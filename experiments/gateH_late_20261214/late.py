"""Keyed directional residuals for DDIM50. No generation or additional network calls."""
from math import isfinite, sqrt
import numpy as np

RADIUS = np.tile(np.hypot(*np.indices((64, 64))).ravel(), 4)
BANDS = ((40, 56), (56, 72))
CUT = .06
PATH_WINDOW = .003


def partial(x, end, template):
    """Partial cosine computed without subtracting nearly equal squared cosines."""
    a = np.asarray([x, end, template], dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != 3 or not np.isfinite(a).all():
        raise ValueError("Invalid input")
    norms = np.linalg.norm(a, axis=1)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("Degenerate state")
    x, end, template = a / norms[:, None]
    u = x - (x @ end) * end
    v = template - (template @ end) * end
    scale = float(np.linalg.norm(u) * np.linalg.norm(v))
    if scale < 1e-6:
        raise ValueError("Unstable residual")
    return float(np.clip((u @ v) / scale, -1., 1.))


def measure(step45, step50, decoded_template):
    states = np.asarray([step45, step50, decoded_template], dtype=np.float64)
    if states.shape != (3, 16384) or not np.isfinite(states).all():
        raise ValueError("Expected flattened 4x64x64 DCT states")
    values = [round(partial(*states[:, (RADIUS >= low) & (RADIUS < high)]), 8)
              for low, high in BANDS]
    return sum(values) / len(values)


def archived(profile):
    z = np.asarray(profile, dtype=np.float64)
    if z.shape != (7, 22) or not np.isfinite(z).all() or (np.abs(z[:, :16]) > 1.000001).any():
        raise ValueError("Invalid trajectory profile")
    if (z[:, 16:] <= 0).any():
        raise ValueError("Empty frequency band")
    for a, c, b, recorded in z[4:6, [4, 5, 10, 15]]:
        # The archive rounds b near 1 to eight places. Bound the residual in
        # numerator space to avoid inflating the rounding error by 1/sqrt(1-b²).
        scale = sqrt(max(0., (1 - b*b) * (1 - c*c)))
        if scale <= 1e-6 or abs(a - b*c - recorded*scale) > 2e-8 + abs(recorded)*2.1e-8/scale:
            raise ValueError("Profile does not reproduce the recorded partial cosine")
    return float(z[4:6, 15].mean())


def accepts(base, early_margin, amplitude_margin, late_score):
    if base is not True:
        return False
    if any(type(v) not in (int, float) or not isfinite(v)
           for v in (early_margin, amplitude_margin, late_score)):
        return False
    return (early_margin >= 0 and amplitude_margin >= 0 and -1 <= late_score <= 1
            and (amplitude_margin > PATH_WINDOW or late_score <= CUT))
