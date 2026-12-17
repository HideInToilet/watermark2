"""
Spatially-Grounded 32-bit Interpretable Local Claim Schema (L32 = 2 x 16-bit claims).

Each 16-bit slot encodes:
  bits 15..11 (5 bits): class_id      (1..30)
  bits 10..9  (2 bits): claim_type    (1=color, 2=presence, 3=count)
  bits  8..5  (4 bits): value         (color 1..11 | size_bin 1..3 | count 2..15)
  bits  4..1  (4 bits): spatial_cell  (0..15 = 4x4 spatial grid cell row*4+col for color/presence;
                                       0 = scene-wide for count)
  bit   0     (1 bit) : even_parity   (parity over bits 15..1)

Total: 32 bits (exact drop-in replacement for L32 in G32 + L32 = 64-bit certificates).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CLASSES: Tuple[str, ...] = (
    "truck", "dog", "cat", "motorcycle", "car", "chair", "person", "bicycle",
    "bus", "train", "boat", "bird", "horse", "sheep", "cow", "bench", "table", "couch",
    "bottle", "cup", "backpack", "umbrella", "handbag", "suitcase",
    "apple", "cake", "potted plant", "bed", "laptop", "clock",
)

COLORS: Tuple[str, ...] = (
    "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "gray", "black", "white",
)

SIZE_BINS: Tuple[str, ...] = ("small", "medium", "large")

# 4x4 human-readable spatial coordinates (row 0..3 = top..bottom, col 0..3 = left..right)
CELL_NAMES: Tuple[str, ...] = tuple(
    f"{r_lbl}-{c_lbl}"
    for r_lbl in ("top", "upper-mid", "lower-mid", "bottom")
    for c_lbl in ("left", "center-left", "center-right", "right")
)

TYPE_TO_ID: Dict[str, int] = {"color": 1, "presence": 2, "count": 3}
ID_TO_TYPE: Dict[int, str] = {v: k for k, v in TYPE_TO_ID.items()}
PRIORITY: Dict[str, int] = {"color": 0, "count": 1, "presence": 2}

WORDS: Dict[str, str] = {word: cls for cls in CLASSES for word in (cls, cls + "s")}
WORDS.update({
    "buses": "bus", "people": "person", "men": "person", "women": "person",
    "man": "person", "woman": "person", "children": "person", "child": "person",
    "boy": "person", "girl": "person", "motorbike": "motorcycle",
    "motorbikes": "motorcycle", "bike": "bicycle", "bikes": "bicycle",
    "desks": "table", "desk": "table", "sofa": "couch", "sofas": "couch",
    "benches": "bench", "couches": "couch", "watches": "clock",
    "plant": "potted plant", "plants": "potted plant", "bag": "handbag",
})

COLOR_WORDS: Dict[str, str] = {c: c for c in COLORS} | {
    "grey": "gray", "silver": "gray", "violet": "purple", "crimson": "red",
    "scarlet": "red", "maroon": "red", "navy": "blue", "cyan": "blue",
    "turquoise": "blue", "emerald": "green", "olive": "green", "gold": "yellow",
    "golden": "yellow", "tan": "brown", "beige": "brown",
}

NUMBERS: Dict[str, int] = {
    w: n for n, w in enumerate((
        "zero", "one", "two", "three", "four", "five",
        "six", "seven", "eight", "nine", "ten",
    ))
}


@dataclass(frozen=True)
class Claim:
    cls: str
    kind: str  # "color" | "presence" | "count"
    value: Any  # color str | size_bin str ("small"/"medium"/"large") | int count
    spatial_cell: int = -1  # -1=ungrounded (open-loop/count), 0..15 = 4x4 grid cell

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class": self.cls,
            "type": self.kind,
            "value": self.value,
            "spatial_cell": int(self.spatial_cell),
        }

    @classmethod
    def from_dict(cls_type, d: Dict[str, Any]) -> "Claim":
        return cls_type(
            cls=str(d["class"]),
            kind=str(d["type"]),
            value=d["value"],
            spatial_cell=int(d.get("spatial_cell", -1)),
        )


def point_to_cell_4x4(cx_norm: float, cy_norm: float) -> int:
    """Map normalized box center (cx, cy) in [0, 1]^2 to 4x4 grid cell index in 0..15."""
    col = min(3, max(0, int(float(cx_norm) * 4.0)))
    row = min(3, max(0, int(float(cy_norm) * 4.0)))
    return row * 4 + col


# Keep alias for backwards compatibility
point_to_cell_3x3 = point_to_cell_4x4


def cell_to_rc(cell: int) -> Tuple[int, int]:
    assert 0 <= cell <= 15
    return cell // 4, cell % 4


def cell_distance_linf(cell_a: int, cell_b: int) -> int:
    """Chebyshev (L_inf) grid distance between two 4x4 cells (0=same, 1=3x3 neighborhood, 2..3=far)."""
    if cell_a < 0 or cell_b < 0:
        return 0
    ra, ca = cell_to_rc(cell_a)
    rb, cb = cell_to_rc(cell_b)
    return max(abs(ra - rb), abs(ca - cb))


def area_to_size_bin(rel_area: float) -> str:
    if rel_area < 0.06:
        return "small"
    if rel_area < 0.22:
        return "medium"
    return "large"


def _even_parity15(val15: int) -> int:
    return bin(val15 & 0x7FFF).count("1") & 1


def pack_claim16(claim: Claim) -> int:
    if claim.cls not in CLASSES:
        raise ValueError(f"Unknown claim class: {claim.cls!r}")
    cls_id = CLASSES.index(claim.cls) + 1
    if claim.kind not in TYPE_TO_ID:
        raise ValueError(f"Unknown claim type: {claim.kind!r}")
    kind_id = TYPE_TO_ID[claim.kind]

    if claim.kind == "color":
        if claim.value not in COLORS:
            raise ValueError(f"Unknown color: {claim.value!r}")
        val_id = COLORS.index(claim.value) + 1
    elif claim.kind == "presence":
        if isinstance(claim.value, int) and 1 <= claim.value <= 3:
            val_id = int(claim.value)
        elif claim.value in SIZE_BINS:
            val_id = SIZE_BINS.index(claim.value) + 1
        else:
            val_id = 2
    elif claim.kind == "count":
        c = int(claim.value)
        if not (2 <= c <= 15):
            raise ValueError(f"Count out of range [2, 15]: {c}")
        val_id = c
    else:
        raise ValueError(f"Unsupported kind: {claim.kind}")

    cell_bits = 0 if claim.spatial_cell < 0 else int(claim.spatial_cell)
    if not (0 <= cell_bits <= 15):
        raise ValueError(f"spatial_cell must be in -1..15, got {claim.spatial_cell}")

    top15 = (cls_id << 10) | (kind_id << 8) | (val_id << 4) | cell_bits
    parity = _even_parity15(top15)
    return (top15 << 1) | parity


def unpack_claim16(word: int, spatial_grounded: bool = True) -> Optional[Claim]:
    if word == 0:
        return None
    if not (0 <= word <= 0xFFFF):
        raise ValueError(f"16-bit word out of range: {word}")
    top15 = word >> 1
    parity = word & 1
    if _even_parity15(top15) != parity:
        raise ValueError("Invalid claim parity bit")
    cls_id = (top15 >> 10) & 0x1F
    kind_id = (top15 >> 8) & 0x03
    val_id = (top15 >> 4) & 0x0F
    cell = top15 & 0x0F

    if not (1 <= cls_id <= len(CLASSES)):
        raise ValueError(f"Invalid class_id: {cls_id}")
    if kind_id not in ID_TO_TYPE:
        raise ValueError(f"Invalid kind_id: {kind_id}")

    cls_name = CLASSES[cls_id - 1]
    kind = ID_TO_TYPE[kind_id]
    if kind == "color":
        if not (1 <= val_id <= len(COLORS)):
            raise ValueError(f"Invalid color id: {val_id}")
        val: Any = COLORS[val_id - 1]
    elif kind == "presence":
        if not (1 <= val_id <= len(SIZE_BINS)):
            raise ValueError(f"Invalid size bin id: {val_id}")
        val = SIZE_BINS[val_id - 1]
    else:
        if not (2 <= val_id <= 15):
            raise ValueError(f"Invalid count: {val_id}")
        val = int(val_id)

    sc = -1 if (kind == "count" or not spatial_grounded) else int(cell)
    return Claim(cls=cls_name, kind=kind, value=val, spatial_cell=sc)


def pack_l32(claims: List[Claim]) -> np.ndarray:
    """Pack up to 2 Claims into an exact 32-bit binary array (uint8 in {0, 1})."""
    if len(claims) > 2:
        raise ValueError(f"L32 supports at most 2 claims, got {len(claims)}")
    words = [pack_claim16(c) for c in claims]
    while len(words) < 2:
        words.append(0)
    raw = b"".join(w.to_bytes(2, "big") for w in words)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).astype(np.uint8)


def unpack_l32(bits: np.ndarray, spatial_grounded: bool = True) -> List[Claim]:
    """Decode a 32-bit binary array into 0..2 validated Claims (raises ValueError on corruption)."""
    arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if arr.size != 32 or not np.all((arr == 0) | (arr == 1)):
        raise ValueError("Expected 32 binary bits")
    raw = np.packbits(arr).tobytes()
    claims: List[Claim] = []
    saw_empty = False
    for off in (0, 2):
        word = int.from_bytes(raw[off:off + 2], "big")
        if word == 0:
            saw_empty = True
            continue
        if saw_empty:
            raise ValueError("Non-empty claim after empty slot")
        c = unpack_claim16(word, spatial_grounded=spatial_grounded)
        assert c is not None
        if c in claims:
            raise ValueError("Duplicate claim in L32")
        claims.append(c)
    return claims


def format_claim_human(claim: Claim) -> str:
    """Render a decoded claim into a crisp plain-English forensic statement."""
    if claim.spatial_cell >= 0 and claim.kind != "count":
        r, c = cell_to_rc(claim.spatial_cell)
        loc = f" @ {CELL_NAMES[claim.spatial_cell]} (grid {r},{c})"
    else:
        loc = " (scene-wide)"
    if claim.kind == "color":
        return f"{claim.value} {claim.cls}{loc}"
    if claim.kind == "count":
        return f"{claim.value} {claim.cls}s{loc}"
    return f"{claim.value} {claim.cls} present{loc}"


def parse_prompt_candidates(caption: str) -> List[Claim]:
    tokens = re.findall(r"[a-z]+|\d+|[,.;]", caption.lower())
    mentions = [
        (i, WORDS[t])
        for i, t in enumerate(tokens)
        if t in WORDS
        and not (
            t in {"truck", "car", "bus", "train", "boat", "table"}
            and i + 1 < len(tokens)
            and tokens[i + 1] in WORDS
        )
    ]
    claims: List[Claim] = []
    for i, cls in mentions:
        preceding = []
        for word in reversed(tokens[max(0, i - 4):i]):
            if word in WORDS or word in {".", ";", "near", "beside", "with", "under", "on", "by"}:
                break
            preceding.append(word)
        colors = {COLOR_WORDS[w] for w in preceding[:3] if w in COLOR_WORDS}
        count = next(
            (NUMBERS.get(w, int(w) if w.isdigit() else None) for w in preceding if w in NUMBERS or w.isdigit()),
            None,
        )
        j = i + 1
        if j < len(tokens) and tokens[j] in {"that", "which"}:
            j += 1
        postposed = j < len(tokens) and tokens[j] in {
            "is", "are", "was", "were", "looks", "look", "appears", "appear", "painted", "colored",
        }
        if postposed:
            j += 1
            while j < len(tokens) and tokens[j] in {"a", "an", "the", "painted", "colored", "bright", "dark", "light"}:
                j += 1
            while j < len(tokens) and tokens[j] in COLOR_WORDS:
                colors.add(COLOR_WORDS[tokens[j]])
                if j + 1 >= len(tokens) or tokens[j + 1] not in {"and", "or", ","}:
                    break
                j += 2

        multi = (
            (count or 0) >= 2
            or (tokens[i] != cls and tokens[i].endswith("s"))
            or sum(name == cls for _, name in mentions) > 1
        )
        subset = multi and bool(re.search(
            r"\b(?:one|some|others?|a few)\s+(?:(?:of them|is|are|being|that are)\s+)*(?:"
            + "|".join(COLOR_WORDS) + r")\b",
            " ".join(tokens),
        ))
        if len(colors) == 1 and not subset:
            claim = Claim(cls=cls, kind="color", value=next(iter(colors)), spatial_cell=-1)
        elif count is not None and 2 <= count <= 15:
            claim = Claim(cls=cls, kind="count", value=int(count), spatial_cell=-1)
        else:
            claim = Claim(cls=cls, kind="presence", value="medium", spatial_cell=-1)
        if claim not in claims:
            claims.append(claim)

    ordered = sorted(claims, key=lambda c: PRIORITY[c.kind])
    strong = {c.cls for c in ordered if c.kind != "presence"}
    chosen: List[Claim] = []
    for c in ordered:
        if c.kind == "presence" and c.cls in strong:
            continue
        if c not in chosen:
            chosen.append(c)
    return chosen
