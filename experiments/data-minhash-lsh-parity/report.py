"""Print measured against closed-form flag rates and estimator error, per layout and similarity."""

import json
import sys
from pathlib import Path


def main() -> int:
    payload = json.loads((Path(__file__).parent / "results.json").read_text())
    header = f"{'layout':<13}{'s':>6}{'flag':>8}{'closed':>8}{'|err|':>8}{'bias':>9}{'rmse':>8}{'closed':>8}"
    print(header + f"{'ratio':>7}")
    for level in payload["runs"][0]["metrics"]["levels"]:
        print(
            f"{level['layout']:<13}{level['similarity']:>6.2f}{level['flag_rate']:>8.4f}"
            f"{level['flag_rate_closed_form']:>8.4f}{level['flag_rate_abs_error']:>8.4f}"
            f"{level['estimate_bias']:>+9.4f}{level['estimate_rmse']:>8.4f}"
            f"{level['estimate_rmse_closed_form']:>8.4f}{level['estimate_rmse_ratio']:>7.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
