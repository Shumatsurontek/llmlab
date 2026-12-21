"""Print one line per hypothesis from `results.json`: the measured number against its threshold."""

import json
import sys
import tomllib
from pathlib import Path

import recovery

HERE = Path(__file__).parent
KINDS = ("clean", "shuffled_words", "repeated_lines", "navigation")
FILTER_HYPOTHESES = (("H1a", "heuristic"), ("H1b", "classifier"), ("H1c", "union"))
SHARE_HYPOTHESES = (("H3a", "heuristic", ">="), ("H3b", "classifier", ">="), ("H4", "random", "<="))


def filter_line(label: str, name: str, report: dict, f1_min: float) -> str:
    verdict = "held" if report["f1"] is not None and report["f1"] >= f1_min else "failed"
    flagged = ", ".join(f"{kind} {report['flagged_share_by_kind'][kind]:.3f}" for kind in KINDS)
    return (
        f"{label} {name}: F1 {report['f1']:.3f} against {f1_min} -> {verdict}; precision "
        f"{report['precision']:.3f}, recall {report['recall']:.3f}; flagged share: {flagged}; retained "
        f"{report['retained_document_share']:.3f} of documents, {report['retained_byte_share']:.3f} of "
        f"bytes; "
        f"{report['seconds']:.2f} s, {report['megabytes_per_second']:.1f} MB/s"
    )


def share_line(label: str, arm: str, sign: str, summary: dict, params: dict) -> str:
    entry = summary["recovered"][arm]
    bound = params["random_recovered_max"] if arm == "random" else params["recovered_min"]
    if entry["share"] is None:
        return f"{label} {arm}: recovered share {sign} {bound} -> {entry['verdict']}"
    return (
        f"{label} {arm}: recovered share {entry['share']:+.3f} +/- {entry['standard_error']:.3f} "
        f"(1 standard error) {sign} {bound} at {params['standard_errors']:g} standard errors "
        f"-> {entry['verdict']}"
    )


def main() -> int:
    metrics = json.loads((HERE / "results.json").read_text())["runs"][0]["metrics"]
    params = tomllib.loads((HERE / "config.toml").read_text())["params"]["recovery"]
    print(f"self checks passed ({len(metrics['self_checks'])}):")
    for check in metrics["self_checks"]:
        print(f"  {check}")
    print(
        f"budget per run: {metrics['budget_bytes']:,} bytes; CPU before training "
        f"{metrics['cpu_seconds_before_training']:.1f} s"
    )
    for arm, summary in metrics["arms"].items():
        shares = ", ".join(f"{kind} {summary['byte_share'][kind]:.3f}" for kind in KINDS)
        print(
            f"  pool {arm}: {summary['documents']:,} documents, {summary['bytes']:,} bytes, "
            f"{summary['passes_over_pool']:.2f} passes; byte share: {shares}"
        )
    training = metrics["classifier_training"]
    print(
        f"classifier: l2 penalty {training['l2_penalty']:g} chosen on its development share, "
        f"F1 on its own training part {training['scores_on_its_own_training_part']['f1']:.3f}, "
        f"{training['seconds']:.1f} s to train"
    )
    for label, name in FILTER_HYPOTHESES:
        print(filter_line(label, name, metrics["filters"][name], params["f1_min"]))

    losses: dict[str, list[float]] = {}
    for run in metrics["arm_runs"]:
        losses.setdefault(run["arm"], []).append(run["val_loss_nats"])
    summary = recovery.summarise(losses, params)
    assert summary == metrics["recovery"], "the stored summary must be what the stored runs give"
    for arm, values in losses.items():
        seeds = ", ".join(f"{value:.4f}" for value in values)
        error = summary["arm_standard_error_nats"][arm]
        print(
            f"  {arm}: seeds {seeds}; mean {summary['arm_mean_nats'][arm]:.4f} +/- {error:.4f} nats per byte"
        )
    gap_verdict = "held" if summary["gap_resolved"] else "failed: shares undecided"
    print(
        f"H2 gap noisy - clean: {summary['gap_nats']:+.4f} +/- {summary['gap_standard_error_nats']:.4f} nats "
        f"against a minimum of {params['gap_min_nats']} -> {gap_verdict}"
    )
    for label, arm, sign in SHARE_HYPOTHESES:
        print(share_line(label, arm, sign, summary, params))
    return 0


if __name__ == "__main__":
    sys.exit(main())
