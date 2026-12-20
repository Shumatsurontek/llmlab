"""Print the throughput ladder: tokens/s, the tokens/s x parameters product, and driver memory."""

import json
import sys
from pathlib import Path

GIB = 2**30


def main() -> int:
    payload = json.loads((Path(__file__).parent / "results.json").read_text())
    rows = [(run["name"], run["metrics"]) for run in payload["runs"]]
    products = {name: m["steady_tokens_per_second"] * m["parameters"] for name, m in rows}
    print(f"{'run':<18}{'parameters':>12}{'steady tok/s':>14}{'tok/s x params':>16}{'driver GiB':>12}")
    for name, m in rows:
        print(
            f"{name:<18}{m['parameters']:>12,}{m['steady_tokens_per_second']:>14,.0f}"
            f"{products[name]:>16.3e}{m['accelerator_allocated_bytes'] / GIB:>12.2f}"
        )
    large = [products[name] for name, _ in rows[1:]]
    print(f"H1 spread of the product over the three larger models: {max(large) / min(large):.2f}x (bound 2x)")
    print(f"H2 smallest larger-model product / 0.85M product: {min(large) / products[rows[0][0]]:.2f}x (>2x)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
