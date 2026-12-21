"""Check the lab's byte-level BPE against a second trainer and an external encoder, and time the trainers."""

import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import tokenizers
from bpe_local import (
    TIE_TO_LARGEST_PAIR,
    TIE_TO_SMALLEST_PAIR,
    rescan_step,
    train_bpe_incremental,
    train_bpe_rescan,
)
from tokenizers import Tokenizer, decoders, models

from llmlab.config import DataConfig
from llmlab.data.text import fetch, split_bytes
from llmlab.tokenizers.bpe import (
    BYTE_VOCAB_SIZE,
    BPETrainingError,
    apply_merges,
    merge_pair,
    token_bytes,
    train_bpe,
)

SMALL_INPUT_WALL_MAX_SECONDS = 60.0
SMALL_INPUTS: tuple[tuple[str, bytes, int], ...] = (
    (
        "mixed-utf8",
        (
            "the quick brown fox jumps over the lazy dog. "
            "she sells sea shells by the sea shore; the shells she sells are sea shells. "
            "aaaa bbbb aaaa abab abab élève naïve 日本語 🙂 "
        ).encode()
        * 40,
        BYTE_VOCAB_SIZE + 100,
    ),
    ("overlapping-runs", b"aaaaabaaaa" * 30 + b"abababab" * 10, BYTE_VOCAB_SIZE + 6),
    ("one-long-run", b"a" * 257, BYTE_VOCAB_SIZE + 5),
    ("pair-count-below-minimum", b"abcdefgh", BYTE_VOCAB_SIZE + 44),
    ("one-token", b"a", BYTE_VOCAB_SIZE + 1),
)
GPT2_PRINTABLE_BYTES = (*range(33, 127), *range(161, 173), *range(174, 256))
UTF8_PROBE_CODE_POINTS = (
    *range(0x80),
    *range(0x80, 0x800),
    *range(0x800, 0xD800, 0x40),
    *range(0xE000, 0x10000, 0x40),
    *range(0x10000, 0x110000, 0x1000),
)
UTF8_REACHABLE_BYTE_VALUES = 243
NOT_A_TRAINER = "from_pretrained"


def outcome(train: Callable[[], tuple]) -> tuple:
    try:
        merges, ids = train()[:2]
    except BPETrainingError as error:
        return ("untrainable", str(error))
    return ("trained", merges.tolist(), ids.tolist())


def check_small_inputs() -> list[dict]:
    deadline = time.perf_counter() + SMALL_INPUT_WALL_MAX_SECONDS
    checked = []
    for name, data, vocab_size in SMALL_INPUTS:
        core = outcome(lambda data=data, vocab_size=vocab_size: train_bpe(data, vocab_size))
        incremental = outcome(
            lambda data=data, vocab_size=vocab_size: train_bpe_incremental(
                data, vocab_size, TIE_TO_SMALLEST_PAIR
            )
        )
        rescan = outcome(
            lambda data=data, vocab_size=vocab_size: train_bpe_rescan(data, vocab_size, deadline)
        )
        assert incremental == core, f"{name}: the incremental trainer differs from the core trainer"
        assert rescan == core, f"{name}: the rescan trainer differs from the core trainer"
        checked.append({"name": name, "bytes": len(data), "vocab_size": vocab_size, "outcome": core[0]})
    return checked


def timed_in_turn(
    calls: dict[str, Callable[[], tuple]], rounds: int
) -> tuple[dict[str, list[tuple]], dict[str, dict]]:
    assert rounds >= 1, "a timing needs at least one sample"
    samples: dict[str, list[float]] = {name: [] for name in calls}
    results: dict[str, list[tuple]] = {name: [] for name in calls}
    for _ in range(rounds):
        for name, call in calls.items():
            started = time.perf_counter()
            results[name].append(call())
            samples[name].append(time.perf_counter() - started)
    timings = {
        name: {
            "samples_seconds": values,
            "min_seconds": min(values),
            "max_seconds": max(values),
            "max_over_min": max(values) / min(values),
        }
        for name, values in samples.items()
    }
    return results, timings


def same_training(left: tuple, right: tuple) -> bool:
    return np.array_equal(left[0], right[0]) and np.array_equal(left[1], right[1])


def time_sampled_rescan_steps(train_bytes: bytes, merges: np.ndarray, sampled: list[int]) -> tuple:
    """Seconds of one rescan step at each sampled merge; `merge_pair` rebuilds the tokens in between."""
    vocab_size = BYTE_VOCAB_SIZE + merges.shape[0]
    ids = np.frombuffer(train_bytes, dtype=np.uint8).astype(np.int32)
    seconds, replayed = [], 0
    for step in sampled:
        for offset in range(replayed, step):
            ids = merge_pair(ids, int(merges[offset, 0]), int(merges[offset, 1]), BYTE_VOCAB_SIZE + offset)
        replayed = step
        tokens = ids.tolist()
        started = time.perf_counter()
        pair, _ = rescan_step(tokens, BYTE_VOCAB_SIZE + step, vocab_size)
        seconds.append(time.perf_counter() - started)
        assert pair == tuple(merges[step].tolist()), f"the rescan step picks another pair at merge {step}"
    return (seconds,)


def measure_speed(train_bytes: bytes, params: dict) -> tuple[dict, tuple, tuple]:
    vocab_size, small, repeats = params["vocab_size"], params["rescan_vocab_size"], params["timing_repeats"]
    strata = params["rescan_sampled_strata"]
    steps, small_steps = vocab_size - BYTE_VOCAB_SIZE, small - BYTE_VOCAB_SIZE
    assert 0 < small_steps < steps, "the rescan vocabulary is a prefix of the full training"
    assert steps % strata == 0, "the merges split into strata of equal width"
    width = steps // strata
    assert small_steps % width == 0, "the rescan prefix must hold a whole number of strata"
    sampled = [width // 2 + width * stratum for stratum in range(strata)]
    replay_merges = train_bpe_incremental(train_bytes, vocab_size, TIE_TO_SMALLEST_PAIR)[0]
    rescan_run_max_seconds = params["rescan_wall_max_seconds"] / repeats

    results, timings = timed_in_turn(
        {
            "rescan_at_rescan_vocab": lambda: train_bpe_rescan(
                train_bytes, small, time.perf_counter() + rescan_run_max_seconds
            ),
            "core_at_rescan_vocab": lambda: train_bpe(train_bytes, small),
            "incremental_at_rescan_vocab": lambda: train_bpe_incremental(
                train_bytes, small, TIE_TO_SMALLEST_PAIR
            ),
            "core": lambda: train_bpe(train_bytes, vocab_size),
            "incremental": lambda: train_bpe_incremental(train_bytes, vocab_size, TIE_TO_SMALLEST_PAIR),
            "rescan_sampled_steps": lambda: time_sampled_rescan_steps(train_bytes, replay_merges, sampled),
        },
        repeats,
    )
    core_small, core, incremental = (
        results[name][-1] for name in ("core_at_rescan_vocab", "core", "incremental")
    )
    assert same_training(results["incremental_at_rescan_vocab"][-1], core_small), (
        "the incremental trainer differs from the core trainer on the training split"
    )
    assert same_training(results["rescan_at_rescan_vocab"][-1], core_small), (
        "the rescan trainer differs from the core trainer on the training split"
    )
    rescan_seconds = timings["rescan_at_rescan_vocab"]["min_seconds"]
    incremental_seconds = timings["incremental"]["min_seconds"]
    core_seconds = timings["core"]["min_seconds"]

    tokens_before = incremental[2]
    scanned_full = int(tokens_before.sum())
    scanned_small = int(tokens_before[:small_steps].sum())
    scan_ratio = scanned_full / scanned_small
    rescan_extrapolated = rescan_seconds * scan_ratio
    core_predicted = timings["core_at_rescan_vocab"]["min_seconds"] * scan_ratio
    step_seconds = np.min([result[0] for result in results["rescan_sampled_steps"]], axis=0)
    sampled_estimate = width * float(step_seconds.sum())
    prefix_estimate = width * float(step_seconds[: small_steps // width].sum())
    speed = timings | {
        "vocab_size": vocab_size,
        "rescan_vocab_size": small,
        "tokens_scanned_full": scanned_full,
        "tokens_scanned_at_rescan_vocab": scanned_small,
        "scan_ratio": scan_ratio,
        "rescan_extrapolated_seconds": rescan_extrapolated,
        "incremental_speedup_over_rescan_extrapolated": rescan_extrapolated / incremental_seconds,
        "incremental_speedup_over_rescan_measured_at_rescan_vocab": rescan_seconds
        / timings["incremental_at_rescan_vocab"]["min_seconds"],
        "incremental_speedup_over_core": core_seconds / incremental_seconds,
        "core_predicted_seconds": core_predicted,
        "core_prediction_relative_error": core_predicted / core_seconds - 1.0,
        "rescan_sampled": {
            "strata": strata,
            "merges_per_stratum": width,
            "sampled_merges": sampled,
            "step_seconds_min": step_seconds.tolist(),
            "estimate_seconds": sampled_estimate,
            "prefix_estimate_seconds": prefix_estimate,
            "prefix_relative_error": prefix_estimate / rescan_seconds - 1.0,
        },
        "incremental_speedup_over_rescan_sampled": sampled_estimate / incremental_seconds,
    }
    return speed, core, incremental


def describe_divergence(reference: np.ndarray, other: np.ndarray, index: int, train_bytes: bytes) -> dict:
    base = BYTE_VOCAB_SIZE + reference.shape[0]
    ids = apply_merges(train_bytes, reference[:index])
    codes = ids[:-1].astype(np.int64) * base + ids[1:]
    table = token_bytes(reference[:index])
    (left, right), (other_left, other_right) = reference[index].tolist(), other[index].tolist()
    count = int(np.count_nonzero(codes == left * base + right))
    other_count = int(np.count_nonzero(codes == other_left * base + other_right))
    return {
        "index": index,
        "reference_pair_latin1": [table[left].decode("latin-1"), table[right].decode("latin-1")],
        "reference_pair_count": count,
        "other_pair_latin1": [table[other_left].decode("latin-1"), table[other_right].decode("latin-1")],
        "other_pair_count": other_count,
        "tied": count == other_count,
    }


def compare_merge_lists(
    reference: np.ndarray, other: np.ndarray, train_bytes: bytes, val_bytes: bytes
) -> dict:
    agree = (reference == other).all(axis=1)
    steps = int(agree.size)
    identical = steps if agree.all() else int(np.argmin(agree))
    strings, other_strings = set(token_bytes(reference)), set(token_bytes(other))
    shared = len(strings & other_strings)
    return {
        "merges": steps,
        "identical_in_order": identical,
        "first_divergence": None
        if identical == steps
        else describe_divergence(reference, other, identical, train_bytes),
        "reference_distinct_byte_strings": len(strings),
        "other_distinct_byte_strings": len(other_strings),
        "shared_byte_strings": shared,
        "shared_fraction_of_reference": shared / len(strings),
        "val_tokens_reference": int(apply_merges(val_bytes, reference).size),
        "val_tokens_other": int(apply_merges(val_bytes, other).size),
    }


def steps_tied_with_next_merge(merges: np.ndarray, pair_counts: np.ndarray) -> int:
    new_ids = BYTE_VOCAB_SIZE + np.arange(merges.shape[0] - 1)
    next_is_older_pair = (merges[1:] != new_ids[:, None]).all(axis=1)
    return int(np.count_nonzero((pair_counts[:-1] == pair_counts[1:]) & next_is_older_pair))


def external_trainer_entry_points() -> list[str]:
    owners = {
        "tokenizers": tokenizers,
        "Tokenizer": Tokenizer,
        "CompiledTokenizer": tokenizers.CompiledTokenizer,
    }
    return [
        f"{owner}.{name}"
        for owner, value in owners.items()
        for name in dir(value)
        if "train" in name.lower() and name != NOT_A_TRAINER
    ]


def byte_alphabet() -> list[str]:
    unprintable = [byte for byte in range(BYTE_VOCAB_SIZE) if byte not in GPT2_PRINTABLE_BYTES]
    shifted = {byte: chr(BYTE_VOCAB_SIZE + rank) for rank, byte in enumerate(unprintable)}
    return [shifted.get(byte, chr(byte)) for byte in range(BYTE_VOCAB_SIZE)]


def external_spec(merges: np.ndarray) -> Tokenizer:
    alphabet = byte_alphabet()
    table = ["".join(alphabet[byte] for byte in token) for token in token_bytes(merges)]
    vocab = {token: index for index, token in enumerate(table)}
    assert len(vocab) == len(table), "the external library keys tokens by string: they must be distinct"
    model = models.BPE(
        vocab,
        [(table[left], table[right]) for left, right in merges.tolist()],
        dropout=None,
        unk_token=None,
        continuing_subword_prefix=None,
        end_of_word_suffix=None,
        fuse_unk=False,
        byte_fallback=False,
        ignore_merges=False,
        byte_level=True,
    )
    spec = Tokenizer(model)
    spec.normalizer = None
    spec.piece_normalizer = None
    spec.pre_tokenizer = None
    spec.post_processor = None
    spec.decoder = decoders.ByteLevel()
    return spec


def external_encode(compiled: tokenizers.CompiledTokenizer, text: str) -> np.ndarray:
    encoding = compiled.encode(
        text, add_special_tokens=False, encode_special_tokens=True, padding=None, truncation=None
    )
    return np.array(encoding.ids, dtype=np.int32)


def check_byte_alphabet() -> int:
    probe = "".join(map(chr, UTF8_PROBE_CODE_POINTS))
    expected = np.frombuffer(probe.encode("utf-8"), dtype=np.uint8)
    obtained = external_encode(external_spec(np.zeros((0, 2), dtype=np.int32)).compile(), probe)
    assert np.array_equal(obtained, expected), (
        "the external library maps a byte to another alphabet character"
    )
    checked = int(np.unique(expected).size)
    assert checked == UTF8_REACHABLE_BYTE_VALUES, "the probe must hold every byte value UTF-8 can produce"
    return checked


def compare_encoders(compiled: tokenizers.CompiledTokenizer, merges: np.ndarray, data: bytes) -> dict:
    text = data.decode("utf-8")
    lab, external = apply_merges(data, merges), external_encode(compiled, text)
    common = min(lab.size, external.size)
    return {
        "bytes": len(data),
        "lab_tokens": int(lab.size),
        "external_tokens": int(external.size),
        "differing_positions_in_common_prefix": int(np.count_nonzero(lab[:common] != external[:common])),
        "identical": bool(np.array_equal(lab, external)),
        "external_decodes_to_text": compiled.decode(external.tolist(), skip_special_tokens=False) == text,
    }


def measure_external(merges: np.ndarray, splits: dict[str, bytes], repeats: int) -> dict:
    spec = external_spec(merges)
    settings = json.loads(spec.to_str(pretty=False))
    compiled = spec.compile()
    train_text = splits["train"].decode("utf-8")
    _, timings = timed_in_turn(
        {
            "external": lambda: (external_encode(spec.compile(), train_text),),
            "lab": lambda: (apply_merges(splits["train"], merges),),
        },
        repeats,
    )
    external_time, lab_time = timings["external"], timings["lab"]
    return {
        "settings": {
            key: settings[key]
            for key in ("normalizer", "piece_normalizer", "pre_tokenizer", "post_processor")
        }
        | {"decoder": settings["decoder"]["type"], "model_byte_level": settings["model"]["byte_level"]},
        "max_threads": tokenizers.get_max_threads(),
        "alphabet_bytes_checked": check_byte_alphabet(),
        "splits": {name: compare_encoders(compiled, merges, data) for name, data in splits.items()},
        "encode_train_compile_included": external_time,
        "lab_apply_merges_train": lab_time,
        "external_encode_speedup": lab_time["min_seconds"] / external_time["min_seconds"],
    }


def decodes_to(ids: np.ndarray, merges: np.ndarray, expected: bytes) -> bool:
    table = token_bytes(merges)
    return b"".join(table[token] for token in ids.tolist()) == expected


def merge_list_sha256(merges: np.ndarray) -> str:
    return hashlib.sha256(merges.astype("<i4").tobytes()).hexdigest()


def main(input_path: str, output_path: str) -> int:
    params = json.loads(Path(input_path).read_text())["params"]
    data = DataConfig(**params["data"])
    path = fetch(data)
    whole = path.read_bytes()
    train_bytes, val_bytes = split_bytes(path, data.val_fraction)
    splits = {"train": train_bytes, "val": val_bytes, "whole_file": whole}
    tokenizers.set_max_threads(params["external_max_threads"])

    small_inputs = check_small_inputs()
    speed, core, incremental = measure_speed(train_bytes, params)
    core_merges, core_ids = core
    incremental_merges, incremental_ids, _, pair_counts = incremental
    largest_merges = train_bpe_incremental(train_bytes, params["vocab_size"], TIE_TO_LARGEST_PAIR)[0]

    distinct = len(set(token_bytes(core_merges)))
    representable = distinct == params["vocab_size"]
    metrics = {
        "corpus": {
            "file_bytes": len(whole),
            "train_bytes": len(train_bytes),
            "val_bytes": len(val_bytes),
            "distinct_byte_values": len(set(whole)),
            "max_byte_value": max(whole),
        },
        "small_inputs": small_inputs,
        "speed": speed,
        "trainer_parity": compare_merge_lists(core_merges, incremental_merges, train_bytes, val_bytes)
        | {"ids_identical": bool(np.array_equal(core_ids, incremental_ids))},
        "tie_break_largest": compare_merge_lists(core_merges, largest_merges, train_bytes, val_bytes),
        "ties": {
            "first_merge_pair_count": int(pair_counts[0]),
            "last_merge_pair_count": int(pair_counts[-1]),
            "steps_tied_with_next_merge": steps_tied_with_next_merge(incremental_merges, pair_counts),
        },
        "external": {
            "library": f"tokenizers=={tokenizers.__version__}",
            "trainer_entry_points": external_trainer_entry_points(),
            "core_distinct_byte_strings": distinct,
            "representable": representable,
            "encoder": measure_external(core_merges, splits, params["timing_repeats"])
            if representable
            else None,
        },
        "round_trip": {
            "train_tokens": int(core_ids.size),
            "core_trainer_ids_equal_apply_merges": bool(
                np.array_equal(core_ids, apply_merges(train_bytes, core_merges))
            ),
            "core_trainer_ids_decode_to_train": decodes_to(core_ids, core_merges, train_bytes),
            "incremental_trainer_ids_decode_to_train": decodes_to(
                incremental_ids, incremental_merges, train_bytes
            ),
            "core_merges_whole_file": decodes_to(apply_merges(whole, core_merges), core_merges, whole),
            "incremental_merges_whole_file": decodes_to(
                apply_merges(whole, incremental_merges), incremental_merges, whole
            ),
        },
        "merge_list_sha256": {
            "core": merge_list_sha256(core_merges),
            "incremental": merge_list_sha256(incremental_merges),
            "incremental_tie_to_largest": merge_list_sha256(largest_merges),
        },
    }
    Path(output_path).write_text(json.dumps(metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
