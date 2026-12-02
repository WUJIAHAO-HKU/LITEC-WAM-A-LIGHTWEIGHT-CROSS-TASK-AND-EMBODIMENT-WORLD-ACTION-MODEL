#!/usr/bin/env python3
"""Build or verify fixed PlugCharger resets with the generic task-state logic."""

from __future__ import annotations

import phase787_rlbench_put_state_entry as base


base.TASK = "plug_charger_in_power_supply"


if __name__ == "__main__":
    base.main()
