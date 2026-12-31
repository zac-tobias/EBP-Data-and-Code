"""Extrinsic belief propagation (EBP) for split-sector decoding.

Tobias & Placke, "Information-Optimal Correlated Decoding of Quantum LDPC Codes" (2026).
"""
from .core import EBP, dem_mats, merged_columns, complement

__all__ = ["EBP", "dem_mats", "merged_columns", "complement"]
