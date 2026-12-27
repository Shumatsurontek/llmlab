"""Models and GPUs the studio offers. Each fact was read on the date and page given."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Protocol

from studio.errors import StudioError


@dataclass(frozen=True, kw_only=True)
class Model:
    """`forgets_thoughts` is true when its template drops the empty thought of an answer once the
    conversation goes on. Each earlier answer to learn is then read a second time, as it was given.
    `answering_time` and `training_time` compare it with LFM3 1.7B, for the same text.
    `weights` counts its numbers once: both Qwen files hold the table of the vocabulary twice."""

    id: str
    name: str
    parameters: str
    weights: int
    blocks: int
    width: int
    revision: str
    download_gb: float
    licence: str
    licence_note: str
    note: str
    answering_time: float
    training_time: dict[str, float]
    thinking_switch: bool
    after_thinking: str
    forgets_thoughts: bool
    lora_modules: tuple[str, ...]
    tried: bool
    checked_on: str
    sources: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Gpu:
    """`overhead_seconds` is what a training job needs besides training: start, download, load, save.
    `tried` is true when real trainings gave its speed."""

    id: str
    name: str
    place: Literal["mac", "modal"]
    memory_gb: int
    usd_per_second: float
    seconds_per_1k_tokens: float
    overhead_seconds: int
    batch_size: int
    tried: bool


@dataclass(frozen=True, kw_only=True)
class Method:
    """`time` compares one step with LoRA's and `memory_gb` is the most that LFM3 1.7B used,
    on each kind of machine.
    Both were measured on small trainings and only serve until a real run of the same kind replaces them.
    """

    id: str
    name: str
    line: str
    uses_rank: bool
    learning_rate: float
    time: dict[str, float]
    memory_gb: dict[str, float]
    whole_model: bool


PRICES_CHECKED_ON = "2026-12-27"
PRICES_SOURCE = "https://modal.com/pricing"
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
DOWNLOAD_USD_PER_GIB = 0.04
EXTRAS_MARGIN = 1.12
MEMORY_CEILING = 2
REGION_FACTOR = {"any": 1.0, "us": 1.15, "eu": 1.15}
GUARD_CORES = 0.125
GUARD_MEMORY_MIB = (128, 512)
USUAL_CARD = "L4"
USUAL_MACHINE = {"region": "any", "cores": 4, "memory_gb": 16}

LFM_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3")
LFM2_MODULES = ("q_proj", "k_proj", "v_proj", "in_proj", "out_proj", "w1", "w2", "w3")
QWEN_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

MODELS = (
    Model(
        id="LiquidAI/LFM3-1.7B",
        name="LFM3 1.7B",
        parameters="1.73B",
        weights=1_728_801_536,
        blocks=24,
        width=2048,
        revision="f72dfe953f534820b0cbbbff63b003fd2d43ced5",
        download_gb=3.5,
        licence="LFM Open License 1.0",
        licence_note="Commercial use only for companies under $10M of yearly revenue",
        note="Reasons before answering by default. The studio turns that off.",
        answering_time=1.0,
        training_time={"mac": 1.1, "modal": 1.0},
        thinking_switch=True,
        after_thinking="",
        forgets_thoughts=False,
        lora_modules=LFM_MODULES,
        tried=True,
        checked_on="2026-12-26",
        sources=("https://huggingface.co/LiquidAI/LFM3-1.7B", "https://docs.liquid.ai/lfm/fine-tuning/trl"),
    ),
    Model(
        id="LiquidAI/LFM2.5-1.2B-Instruct",
        name="LFM2.5 1.2B Instruct",
        parameters="1.17B",
        weights=1_170_340_608,
        blocks=16,
        width=2048,
        revision="b9d816ab510f9a28dca37cb182e9da8b0226e13c",
        download_gb=2.4,
        licence="LFM Open License 1.0",
        licence_note="Commercial use only for companies under $10M of yearly revenue",
        note="The previous generation, without reasoning.",
        answering_time=0.7,
        training_time={"mac": 0.8, "modal": 0.7},
        thinking_switch=False,
        after_thinking="",
        forgets_thoughts=False,
        lora_modules=LFM2_MODULES,
        tried=True,
        checked_on="2026-12-26",
        sources=("https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct",),
    ),
    Model(
        id="Qwen/Qwen3-0.6B",
        name="Qwen3 0.6B",
        parameters="0.6B",
        weights=596_049_920,
        blocks=28,
        width=1024,
        revision="c1899de289a04d12100db370d81485cdf75e47ca",
        download_gb=1.5,
        licence="Apache 2.0",
        licence_note="Commercial use allowed",
        note="The smallest and cheapest to try. The studio turns its reasoning off.",
        answering_time=0.4,
        training_time={"mac": 0.75, "modal": 0.4},
        thinking_switch=True,
        after_thinking="\n\n",
        forgets_thoughts=True,
        lora_modules=QWEN_MODULES,
        tried=True,
        checked_on="2026-12-26",
        sources=("https://huggingface.co/Qwen/Qwen3-0.6B", "https://huggingface.co/docs/trl/sft_trainer"),
    ),
    Model(
        id="Qwen/Qwen3-1.7B",
        name="Qwen3 1.7B",
        parameters="1.7B",
        weights=1_720_574_976,
        blocks=28,
        width=2048,
        revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        download_gb=4.1,
        licence="Apache 2.0",
        licence_note="Commercial use allowed",
        note="Same size as LFM3, with a licence that allows any use.",
        answering_time=1.0,
        training_time={"mac": 1.0, "modal": 1.0},
        thinking_switch=True,
        after_thinking="\n\n",
        forgets_thoughts=True,
        lora_modules=QWEN_MODULES,
        tried=True,
        checked_on="2026-12-26",
        sources=("https://huggingface.co/Qwen/Qwen3-1.7B", "https://huggingface.co/docs/trl/sft_trainer"),
    ),
)

GPUS = (
    Gpu(
        id="mac",
        name="This Mac",
        place="mac",
        memory_gb=0,
        usd_per_second=0.0,
        seconds_per_1k_tokens=1.5,
        overhead_seconds=30,
        batch_size=8,
        tried=True,
    ),
    Gpu(
        id="L4",
        name="Modal, L4",
        place="modal",
        memory_gb=24,
        usd_per_second=0.000206,
        seconds_per_1k_tokens=0.8,
        overhead_seconds=180,
        batch_size=16,
        tried=True,
    ),
    Gpu(
        id="A10",
        name="Modal, A10",
        place="modal",
        memory_gb=24,
        usd_per_second=0.000275,
        seconds_per_1k_tokens=0.4,
        overhead_seconds=180,
        batch_size=16,
        tried=False,
    ),
    Gpu(
        id="L40S",
        name="Modal, L40S",
        place="modal",
        memory_gb=48,
        usd_per_second=0.000553,
        seconds_per_1k_tokens=0.3,
        overhead_seconds=180,
        batch_size=16,
        tried=False,
    ),
    Gpu(
        id="A100-40GB",
        name="Modal, A100 40 GB",
        place="modal",
        memory_gb=40,
        usd_per_second=0.000608,
        seconds_per_1k_tokens=0.25,
        overhead_seconds=180,
        batch_size=16,
        tried=False,
    ),
    Gpu(
        id="A100-80GB",
        name="Modal, A100 80 GB",
        place="modal",
        memory_gb=80,
        usd_per_second=0.000747,
        seconds_per_1k_tokens=0.25,
        overhead_seconds=180,
        batch_size=16,
        tried=False,
    ),
    Gpu(
        id="H100",
        name="Modal, H100",
        place="modal",
        memory_gb=80,
        usd_per_second=0.001192,
        seconds_per_1k_tokens=0.2,
        overhead_seconds=180,
        batch_size=16,
        tried=False,
    ),
    Gpu(
        id="H200",
        name="Modal, H200",
        place="modal",
        memory_gb=141,
        usd_per_second=0.001386,
        seconds_per_1k_tokens=0.18,
        overhead_seconds=180,
        batch_size=16,
        tried=False,
    ),
)
CARDS = tuple(machine for machine in GPUS if machine.place == "modal")
METHODS = (
    Method(
        id="lora",
        name="LoRA",
        line="Trains a small add-on and leaves the model as it is.",
        uses_rank=True,
        learning_rate=2e-4,
        time={"mac": 1.0, "modal": 1.0},
        memory_gb={"mac": 10.0, "modal": 4.4},
        whole_model=False,
    ),
    Method(
        id="loraplus",
        name="LoRA+",
        line="LoRA whose second half learns 16 times faster.",
        uses_rank=True,
        learning_rate=1e-4,
        time={"mac": 1.0, "modal": 1.0},
        memory_gb={"mac": 10.0, "modal": 4.4},
        whole_model=False,
    ),
    Method(
        id="dora",
        name="DoRA",
        line="LoRA that also learns how strong each change is.",
        uses_rank=True,
        learning_rate=2e-4,
        time={"mac": 2.0, "modal": 2.2},
        memory_gb={"mac": 13.2, "modal": 4.6},
        whole_model=False,
    ),
    Method(
        id="qlora",
        name="QLoRA",
        line="LoRA on a model squeezed to 4 bits.",
        uses_rank=True,
        learning_rate=2e-4,
        time={"mac": 1.1, "modal": 1.3},
        memory_gb={"mac": 6.6, "modal": 1.8},
        whole_model=False,
    ),
    Method(
        id="full",
        name="Full fine-tuning",
        line="Changes every weight. It can score lower elsewhere.",
        uses_rank=False,
        learning_rate=2e-5,
        time={"mac": 3.6, "modal": 1.4},
        memory_gb={"mac": 41.7, "modal": 18.7},
        whole_model=True,
    ),
)
MEMORY_MEASURED_ON = MODELS[0].id
DEFAULT_MODEL = MODELS[0].id


def model(model_id: str) -> Model:
    for entry in MODELS:
        if entry.id == model_id:
            return entry
    raise StudioError(f"{model_id!r} is not in the list of checked models")


def gpu(gpu_id: str) -> Gpu:
    for entry in GPUS:
        if entry.id == gpu_id:
            return entry
    raise StudioError(f"{gpu_id!r} is not in the list of GPUs")


def method(method_id: str) -> Method:
    for entry in METHODS:
        if entry.id == method_id:
            return entry
    raise StudioError(f"{method_id!r} is not in the list of training methods")


def download_gb(model_id: str, method_id: str) -> float:
    """What comes back from a rented machine. An add-on is too small to change a price."""
    return model(model_id).download_gb if method(method_id).whole_model else 0.0


def download_usd(gpu_id: str, gigabytes: float) -> float:
    return 0.0 if gpu(gpu_id).place == "mac" else gigabytes * 1e9 / 2**30 * DOWNLOAD_USD_PER_GIB


class Rented(Protocol):
    """What the price of a machine depends on. Settings and jobs both say it."""

    gpu: str
    region: str
    cores: int
    memory_gb: int


def _usd_per_second(machine: Rented, memory_gb: int) -> float:
    chosen = gpu(machine.gpu)
    if chosen.place == "mac":
        return 0.0
    guard_gb = GUARD_MEMORY_MIB[1] / 1024
    cores, memory = machine.cores + GUARD_CORES, memory_gb + guard_gb
    beside = cores * CPU_USD_PER_CORE_SECOND + memory * MEMORY_USD_PER_GIB_SECOND
    return (chosen.usd_per_second + beside) * REGION_FACTOR[machine.region] * EXTRAS_MARGIN


def usd_per_second(machine: Rented) -> float:
    """The full price of the machine and its guard, with a margin for what Modal adds."""
    return _usd_per_second(machine, machine.memory_gb)


def most_usd_per_second(machine: Rented) -> float:
    """Modal bills the memory used when it is more than what was asked, up to the ceiling a job sets."""
    return _usd_per_second(machine, machine.memory_gb * MEMORY_CEILING)


def as_dicts(entries: tuple) -> list[dict]:
    return [asdict(entry) for entry in entries]
