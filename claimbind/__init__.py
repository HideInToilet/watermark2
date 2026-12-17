"""ClaimBind: Closed-Loop Spatially-Grounded Interpretable Claim Watermarking."""
from .carrier import (
    GoldilocksMidBandCarrier,
    HybridClaimCarrier,
    HybridClaimConfig,
    MidBandConfig,
    PilotSlotCarrier,
    PilotSlotConfig,
    SpreadSignXORCarrier,
)
from .schema import (
    CLASSES,
    COLORS,
    CELL_NAMES,
    Claim,
    cell_distance_linf,
    format_claim_human,
    pack_l32,
    parse_prompt_candidates,
    point_to_cell_4x4,
    unpack_l32,
)

__all__ = [
    "GoldilocksMidBandCarrier",
    "MidBandConfig",
    "PilotSlotCarrier",
    "PilotSlotConfig",
    "SpreadSignXORCarrier",
    "CLASSES",
    "COLORS",
    "CELL_NAMES",
    "Claim",
    "cell_distance_linf",
    "format_claim_human",
    "pack_l32",
    "parse_prompt_candidates",
    "point_to_cell_4x4",
    "unpack_l32",
]
