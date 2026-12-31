"""Extrinsic belief propagation (EBP) for split X/Z decoding problems.

Tobias & Placke, "Information-Optimal Correlated Decoding of Quantum LDPC Codes",
arXiv:2612.29412 (2026).
"""
from .core import EBP, dem_mats, merged_columns, complement

__all__ = ["EBP", "dem_mats", "merged_columns", "complement"]
