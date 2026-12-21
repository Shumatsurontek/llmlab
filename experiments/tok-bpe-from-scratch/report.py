"""Print each hypothesis of the README against results.json, with the verdict its threshold gives."""

import json
import sys
from pathlib import Path

SPEEDUP_OVER_RESCAN_MIN = 50.0
SPEEDUP_OVER_CORE_EXPECTED = (3.0, 8.0)
CORE_PREDICTION_ERROR_MAX = 0.25
TIE_DIVERGENCE_INDEX_EXPECTED = (50, 400)
TIE_SHARED_STRINGS_MIN = 0.95
TIE_VAL_LENGTH_DIFFERENCE_MAX = 0.005
EXTERNAL_ENCODE_SPEEDUP_MIN = 10.0
SAMPLED_PREFIX_ERROR_MAX = 0.10
SAMPLED_OVER_EXTRAPOLATED_EXPECTED = (1.10, 1.40)
VERDICTS = {True: "held", False: "FAILED"}


def timing_row(name: str, vocab_size: int, timing: dict) -> str:
    samples = " ".join(f"{sample:.3f}" for sample in timing["samples_seconds"])
    return (
        f"  {name:<12}{vocab_size:>6}{timing['min_seconds']:>10.3f}{timing['max_seconds']:>10.3f}"
        f"{timing['max_over_min']:>9.2f}   {samples}"
    )


def divergence_line(divergence: dict | None) -> str:
    if divergence is None:
        return "  first divergence: none"
    return (
        f"  first divergence at merge {divergence['index']}: reference "
        f"{divergence['reference_pair_latin1']!r} x{divergence['reference_pair_count']}, other "
        f"{divergence['other_pair_latin1']!r} "
        f"x{divergence['other_pair_count']}, tied {divergence['tied']}"
    )


def print_parity(metrics: dict) -> None:
    parity, external, trip = metrics["trainer_parity"], metrics["external"], metrics["round_trip"]
    print(f"H1 external trainer entry points found: {external['trainer_entry_points']} -> not tested")
    held = parity["identical_in_order"] == parity["merges"] and parity["ids_identical"]
    print(
        f"H2 core vs incremental: {parity['identical_in_order']} of {parity['merges']} merges identical in "
        f"order, ids identical {parity['ids_identical']} -> {VERDICTS[held]}"
    )
    print(divergence_line(parity["first_divergence"]))
    print(f"  merge list sha256: {metrics['merge_list_sha256']}")
    encoder = external["encoder"]
    held = (
        encoder is not None
        and encoder["splits"]["train"]["identical"]
        and encoder["splits"]["val"]["identical"]
    )
    print(
        f"H3 {external['library']}: {external['core_distinct_byte_strings']} distinct byte strings, "
        f"representable {external['representable']} -> {VERDICTS[held]}"
    )
    splits = {} if encoder is None else encoder["splits"]
    for name, split in splits.items():
        print(
            f"  {name:<11}{split['bytes']:>9} bytes  lab {split['lab_tokens']:>7}  external "
            f"{split['external_tokens']:>7}  differing {split['differing_positions_in_common_prefix']}  "
            f"identical {split['identical']}  external round trip {split['external_decodes_to_text']}"
        )
    settings = None if encoder is None else encoder["settings"] | {"max_threads": encoder["max_threads"]}
    print(f"  settings: {settings}")
    print(f"  alphabet bytes checked: {None if encoder is None else encoder['alphabet_bytes_checked']}")
    held = (
        all(value for key, value in trip.items() if key != "train_tokens")
        and encoder is not None
        and encoder["splits"]["whole_file"]["external_decodes_to_text"]
    )
    print(f"H4 round trip: {trip} -> {VERDICTS[held]}")


def print_speed(metrics: dict) -> None:
    speed = metrics["speed"]
    full, small = speed["vocab_size"], speed["rescan_vocab_size"]
    print(f"  {'trainer':<12}{'vocab':>6}{'min s':>10}{'max s':>10}{'max/min':>9}   samples")
    print(timing_row("rescan", small, speed["rescan_at_rescan_vocab"]))
    print(timing_row("core", small, speed["core_at_rescan_vocab"]))
    print(timing_row("incremental", small, speed["incremental_at_rescan_vocab"]))
    print(timing_row("core", full, speed["core"]))
    print(timing_row("incremental", full, speed["incremental"]))
    ratio = speed["incremental_speedup_over_rescan_extrapolated"]
    print(
        f"H5 rescan extrapolated to {full}: {speed['rescan_extrapolated_seconds']:.1f} s "
        f"(x{speed['scan_ratio']:.3f} tokens scanned: {speed['tokens_scanned_full']} / "
        f"{speed['tokens_scanned_at_rescan_vocab']}); incremental {ratio:.1f} times faster "
        f"-> {VERDICTS[ratio >= SPEEDUP_OVER_RESCAN_MIN]}"
    )
    over_core = speed["incremental_speedup_over_core"]
    measured = speed["incremental_speedup_over_rescan_measured_at_rescan_vocab"]
    low, high = SPEEDUP_OVER_CORE_EXPECTED
    held = low <= over_core <= high and measured < SPEEDUP_OVER_RESCAN_MIN
    print(
        f"H6 incremental over core at {full}: {over_core:.1f} times (expected {low:.0f} to {high:.0f}); "
        f"over rescan measured at {small}: {measured:.1f} times -> {VERDICTS[held]}"
    )
    error = speed["core_prediction_relative_error"]
    print(
        f"H7 core predicted {speed['core_predicted_seconds']:.1f} s, measured "
        f"{speed['core']['min_seconds']:.1f} s, error {error:+.1%} "
        f"-> {VERDICTS[abs(error) <= CORE_PREDICTION_ERROR_MAX]}"
    )


def print_tie_break(metrics: dict) -> None:
    tie, ties = metrics["tie_break_largest"], metrics["ties"]
    divergence = tie["first_divergence"]
    length_gap = tie["val_tokens_other"] / tie["val_tokens_reference"] - 1.0
    low, high = TIE_DIVERGENCE_INDEX_EXPECTED
    held = (
        divergence is not None
        and low <= divergence["index"] <= high
        and divergence["tied"]
        and tie["shared_fraction_of_reference"] >= TIE_SHARED_STRINGS_MIN
        and abs(length_gap) <= TIE_VAL_LENGTH_DIFFERENCE_MAX
    )
    print(
        f"H8 ties to the largest pair: {tie['identical_in_order']} of {tie['merges']} merges identical in "
        f"order; shared byte strings {tie['shared_byte_strings']} of "
        f"{tie['reference_distinct_byte_strings']} "
        f"({tie['shared_fraction_of_reference']:.2%}); validation tokens {tie['val_tokens_reference']} vs "
        f"{tie['val_tokens_other']} ({length_gap:+.3%}) -> {VERDICTS[held]}"
    )
    print(divergence_line(divergence))
    print(
        f"  merged pair count: first {ties['first_merge_pair_count']}, last {ties['last_merge_pair_count']}; "
        f"steps tied with the next merge: {ties['steps_tied_with_next_merge']} of {tie['merges'] - 1}"
    )


def print_sampled_rescan(metrics: dict) -> None:
    speed = metrics["speed"]
    sampled = speed["rescan_sampled"]
    error = sampled["prefix_relative_error"]
    over = sampled["estimate_seconds"] / speed["rescan_extrapolated_seconds"]
    low, high = SAMPLED_OVER_EXTRAPOLATED_EXPECTED
    held = abs(error) <= SAMPLED_PREFIX_ERROR_MAX and low <= over <= high
    ratio = speed["incremental_speedup_over_rescan_sampled"]
    print(
        f"H10 rescan from {sampled['strata']} sampled steps: {sampled['estimate_seconds']:.1f} s at "
        f"{speed['vocab_size']}, {over:.2f} times the extrapolation (expected {low:.2f} to {high:.2f}); "
        f"on the measured prefix {sampled['prefix_estimate_seconds']:.2f} s against "
        f"{speed['rescan_at_rescan_vocab']['min_seconds']:.2f} s, error {error:+.1%} -> {VERDICTS[held]}"
    )
    print(
        f"  incremental {ratio:.1f} times faster than the sampled-step estimate "
        f"(threshold of H5: {SPEEDUP_OVER_RESCAN_MIN:.0f}); step seconds first "
        f"{sampled['step_seconds_min'][0]:.4f}, last {sampled['step_seconds_min'][-1]:.4f}"
    )
    print("  " + timing_row("sampled", speed["vocab_size"], speed["rescan_sampled_steps"]).strip())


def print_encode_speed(metrics: dict) -> None:
    encoder = metrics["external"]["encoder"]
    if encoder is None:
        print("H9 external encoder not built -> FAILED")
        return
    gain = encoder["external_encode_speedup"]
    print(
        f"H9 encode training split: external {encoder['encode_train_compile_included']['min_seconds']:.3f} s "
        f"(max/min {encoder['encode_train_compile_included']['max_over_min']:.2f}), apply_merges "
        f"{encoder['lab_apply_merges_train']['min_seconds']:.3f} s "
        f"(max/min {encoder['lab_apply_merges_train']['max_over_min']:.2f}), {gain:.1f} times "
        f"-> {VERDICTS[gain >= EXTERNAL_ENCODE_SPEEDUP_MIN]}"
    )


def main() -> int:
    payload = json.loads((Path(__file__).parent / "results.json").read_text())
    metrics = payload["runs"][0]["metrics"]
    print(f"corpus: {metrics['corpus']}")
    print(f"small inputs: {[(case['name'], case['outcome']) for case in metrics['small_inputs']]}")
    print_parity(metrics)
    print_speed(metrics)
    print_tie_break(metrics)
    print_encode_speed(metrics)
    print_sampled_rescan(metrics)
    print(f"wall: {metrics['wall_seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
