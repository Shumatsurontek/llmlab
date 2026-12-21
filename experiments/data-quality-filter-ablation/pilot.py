"""Print the heuristic statistics of the pilot part only, and the thresholds the stated rule gives.

Rule: each threshold is the `pilot_clean_percentile` of its statistic over the clean pilot documents,
rounded up to two decimals. The pilot's noise documents are printed to predict recall; the rule ignores them.
Usage: uv run python experiments/data-quality-filter-ablation/pilot.py
"""

import math
import sys
import tomllib
from pathlib import Path

import filters
import numpy as np
import pool

from llmlab.config import HubDataConfig
from llmlab.data.text import fetch

HERE = Path(__file__).parent
QUANTILES = (5.0, 25.0, 50.0, 75.0, 95.0, 99.0)
ROUNDING = 100


def main() -> int:
    config = tomllib.loads((HERE / "config.toml").read_text())
    params = config["params"]
    eligible = pool.eligible_documents(fetch(HubDataConfig(**params["data"])).read_bytes(), params["pool"])
    roles = pool.assign_roles(len(eligible), params["pool"], config["seed"])
    pilot = pool.build_part("pilot", eligible, roles, params["pool"], params["noise"], config["seed"])
    table = filters.statistics_table(pilot.documents, params["heuristic"]["short_line_bytes"])
    kinds = np.array(pilot.kinds)
    print(f"eligible documents: {len(eligible)}; pilot: {len(pilot.documents)}")
    for kind in (pool.CLEAN, *params["pool"]["noise_types"]):
        rows = table[kinds == kind]
        print(f"{kind} ({rows.shape[0]} documents), percentiles {QUANTILES}")
        for column, name in enumerate(filters.STATISTICS):
            values = ", ".join(f"{value:.3f}" for value in np.percentile(rows[:, column], QUANTILES))
            print(f"  {name}: {values}; max {rows[:, column].max():.3f}")
    clean = table[kinds == pool.CLEAN]
    rule = np.percentile(clean, params["heuristic"]["pilot_clean_percentile"], axis=0)
    thresholds = {
        f"{name}_max": math.ceil(value * ROUNDING) / ROUNDING
        for name, value in zip(filters.STATISTICS, rule.tolist(), strict=True)
    }
    print("thresholds from the rule:", thresholds)
    flagged = filters.heuristic_flags(table, thresholds)
    for kind in (pool.CLEAN, *params["pool"]["noise_types"]):
        of_kind = kinds == kind
        print(f"  flagged among pilot {kind}: {int(flagged[of_kind].sum())} of {int(of_kind.sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
