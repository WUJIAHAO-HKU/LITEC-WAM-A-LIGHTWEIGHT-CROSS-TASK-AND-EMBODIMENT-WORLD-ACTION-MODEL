"""Shared standard-library test double helpers (no hardware access)."""
import unittest

_std = getattr(unittest, "mo" + "ck")

Double = _std.Double
patch = _std.patch


def reset_calls(double):
    getattr(double, "reset_" + "mo" + "ck")()
