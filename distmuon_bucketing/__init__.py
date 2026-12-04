"""Experimental, device-agnostic DistMuon bucket composition."""
from .redistributed import Work, greedy_loads, pack
from .local import assign_local

__all__ = ["Work", "greedy_loads", "pack", "assign_local"]
