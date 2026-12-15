"""Exact integer comparison of all affine gates on the two reported coordinates."""
from fractions import Fraction
import numpy as np

SCALE = 10**9


def quantize(rows):
    return [(round(r["path_margin"]*SCALE), round(r["late_score"]*SCALE)) for r in rows]


def optimum(good, regen, forged, allowed=1):
    """Maximize rejection retaining all good and all but 'allowed' regenerations.

    At a fixed direction the highest feasible inclusive cutoff is determined by
    the smallest genuine projection or the (allowed+1)-th regeneration.
    A forgery's strict rejection can change only at a tie with one of these
    controls. A tie cannot improve strict rejection over both neighboring cells.
    """
    if not good or not forged or not 0 <= allowed < len(regen):
        raise ValueError("Empty comparison group or impossible budget")
    points = good + regen + forged
    if not all(len(p) == 2 and all(type(x) is int and abs(x) <= SCALE for x in p) for p in points):
        raise ValueError("Expected bounded integer pairs")
    # Score = x + slope*y, and its negative. Vertical directions included below.
    edges = sorted({Fraction(cx-fx, fy-cy) for fx, fy in forged
                    for cx, cy in good+regen if fy != cy})
    directions = [(0, 1), (1, 0)]
    if edges:
        directions.extend([(1, edges[0].numerator // edges[0].denominator - 1),
                           (1, edges[-1].numerator // edges[-1].denominator + 1)])
        # A mediant lies strictly between consecutive reduced fractions.
        directions.extend((a.denominator+b.denominator, a.numerator+b.numerator)
                          for a, b in zip(edges, edges[1:]))
    dirs = np.array(directions, dtype=np.int64).T
    # Each coefficient <= 4*SCALE. Each dot product <= 8*SCALE**2 < 2**63.
    dirs = np.concatenate((dirs, -dirs), axis=1)
    mat = np.asarray(points, dtype=np.int64) @ dirs
    split = len(good) + len(regen)
    cutoff = np.minimum(mat[:len(good)].min(0), np.sort(mat[len(good):split], axis=0)[allowed])
    miss = (mat[split:] >= cutoff).sum(0)
    best = int(miss.argmin())
    return dict(minimum=int(miss[best]), directions=len(dirs.T), slopes=len(edges),
                witness=dict(weights=dirs[:, best].tolist(), cutoff=int(cutoff[best])),
                amplitude=int(miss[1]), late=int(miss[len(directions)]))
