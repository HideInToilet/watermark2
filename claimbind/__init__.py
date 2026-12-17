"""ClaimBind: Closed-Loop Spatially-Grounded Interpretable Claim Watermarking."""
from .carrier import GoldilocksMidBandCarrier, MidBandConfig, SpreadSignXORCarrier
from .schema import (
    CLASSES,
    COLORS,
    CELL_NAMES,
    Claim,
    cell_distance_linf,
    format_claim_human,
    pack_l32,
    parse_prompt_candidates,
    point_to_cell_3x3,
    unpack_l32,
)

__all__ = [
    "GoldilocksMidBandCarrier",
    "MidBandConfig",
    "SpreadSignXORCarrier",
    "CLASSES",
    "COLORS",
    "CELL_NAMES",
    "Claim",
    "cell_distance_linf",
    "format_claim_human",
    "pack_l32",
    "parse_prompt_candidates",
    "point_to_cell_3x3",
    "unpack_l32",
]
