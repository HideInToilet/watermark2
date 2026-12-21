"""Enumerative source coding of one or two object claims with a directed relation.

The caller selects the format explicitly. Legacy payloads have their own decoder.
The public dictionary is fixed for a deployment. No per-image vocabulary is needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isqrt

import numpy as np
from claimbind.schema import Claim, COLORS, SIZE_BINS

OBJECTS = tuple(sorted("""airplane|apple|backpack|banana|baseball bat|baseball glove|bear|bed|bench|bicycle|bird|boat|book|bottle|bowl|broccoli|bus|cake|car|carrot|cat|cell phone|chair|clock|computer keyboard|computer mouse|couch|cow|cup|dining table|dog|donut|elephant|fire hydrant|fork|frisbee|giraffe|hair drier|handbag|horse|hot dog|kite|knife|laptop|microwave|motorcycle|orange|oven|parking meter|person|pizza|potted plant|refrigerator|sandwich|scissors|sheep|sink|skateboard|skis|snowboard|spoon|sports ball|stop sign|suitcase|surfboard|table|teddy bear|tennis racket|tie|toaster|toilet|toothbrush|traffic light|train|truck|tv|tv remote|umbrella|vase|wine glass|zebra""".split("|")))
RELATIONS = ("none", "left of", "right of", "above", "below")
INVERSE = dict(zip(RELATIONS, ("none", "right of", "left of", "below", "above"), strict=True))
LOCAL = (
    (("presence", None, -1),)
    + tuple(("presence", size, cell) for size in SIZE_BINS for cell in range(16))
    + tuple(("color", name, cell) for name in COLORS for cell in range(-1, 16))
    + tuple(("count", n, -1) for n in range(2, 16))
)
LOOKUP = {v: i for i, v in enumerate(LOCAL)}
N = len(OBJECTS) * len(LOCAL)
CAPACITY = 1 + N + len(RELATIONS) * N * (N - 1) // 2
if len(OBJECTS) != len(set(OBJECTS)) or len(LOCAL) != len(LOOKUP) or CAPACITY > 1 << 30:
    raise ValueError("Invalid codebook")


def atom(c):
    if not isinstance(c, Claim) or type(c.spatial_cell) is not int:
        raise ValueError("Expected a typed object claim")
    if c.kind == "count" and type(c.value) is not int:
        raise ValueError("Count must be an integer")
    try:
        return OBJECTS.index(c.cls) * len(LOCAL) + LOOKUP[c.kind, c.value, c.spatial_cell]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("Claim outside dictionary") from exc


def unrank_atom(i):
    if type(i) is not int or not 0 <= i < N:
        raise ValueError("Invalid atom rank")
    j, k = divmod(i, len(LOCAL))
    return Claim(OBJECTS[j], *LOCAL[k])


@dataclass(frozen=True)
class Statement:
    """The first endpoint bears the given relation to the second endpoint."""
    claims: tuple[Claim, ...]
    relation: str = "none"

    def canonical(self):
        if not isinstance(self.claims, tuple) or len(self.claims) not in (1, 2):
            raise ValueError("Expected one or two claims")
        ids = tuple(map(atom, self.claims))
        if self.relation not in RELATIONS or len(set(ids)) != len(ids):
            raise ValueError("Invalid pair")
        if self.relation != "none" and (
            len(ids) != 2 or self.claims[0].cls == self.claims[1].cls
            or any(c.kind == "count" for c in self.claims)
        ):
            raise ValueError("Relation requires two distinct object classes")
        if len(ids) == 2 and ids[0] > ids[1]:
            return Statement(self.claims[::-1], INVERSE[self.relation])
        return self


def rank(s):
    s = s.canonical()
    i, *other = map(atom, s.claims)
    if not other:
        return 1 + i
    j, = other
    return 1 + N + len(RELATIONS) * (j * (j - 1) // 2 + i) + RELATIONS.index(s.relation)


def unrank(value):
    if type(value) is not int or not 1 <= value < CAPACITY:
        raise ValueError("Invalid statement rank")
    if value <= N:
        return Statement((unrank_atom(value - 1),))
    k, r = divmod(value - 1 - N, len(RELATIONS))
    j = (1 + isqrt(1 + 8 * k)) // 2
    i = k - j * (j - 1) // 2
    return Statement((unrank_atom(i), unrank_atom(j)), RELATIONS[r]).canonical()


def pack(s):
    v = rank(s)
    payload = np.unpackbits(np.frombuffer(v.to_bytes(4, "big"), dtype=np.uint8))[2:].reshape(2, 15)
    return np.column_stack((payload, np.bitwise_xor.reduce(payload, axis=1))).reshape(32)


def unpack(bits):
    bits = np.asarray(bits)
    if bits.shape != (32,) or bits.dtype.kind not in "iub" or not np.isin(bits, (0, 1)).all():
        raise ValueError("Expected 32 bits")
    words = bits.astype(np.uint8).reshape(2, 16)
    if np.bitwise_xor.reduce(words, axis=1).any():
        raise ValueError("Parity mismatch")
    data = np.concatenate(([0, 0], words[:, :15].ravel())).astype(np.uint8)
    return unrank(int.from_bytes(np.packbits(data).tobytes(), "big"))


def from_metadata(record):
    """Map the declared positive GenEval object graph. Counts above one are exact."""
    incl = record["include"]
    claims = []
    relation = "none"
    for j, item in enumerate(incl):
        if set(item) - {"class", "count", "color", "position"}:
            raise ValueError("Unknown object field")
        cls, n = item["class"], item["count"]
        if type(n) is not int or n < 1 or (n > 1 and "color" in item):
            raise ValueError("Unsupported quantity")
        if "position" in item:
            p, ref = item["position"]
            if j != 1 or ref != 0 or p not in RELATIONS[1:]:
                raise ValueError("Unsupported relation")
            relation = INVERSE[p]
        if n > 1:
            claims.append(Claim(cls, "count", n))
        elif "color" in item:
            claims.append(Claim(cls, "color", item["color"]))
        else:
            claims.append(Claim(cls, "presence", None))
    expected = [{"class": incl[0]["class"], "count": incl[0]["count"]+1}] if (
        len(incl) == 1 and incl[0]["count"] > 1) else []
    if record.get("exclude", []) != expected:
        raise ValueError("Unrepresented exclusion")
    return Statement(tuple(claims), relation).canonical()
