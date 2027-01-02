"""What each training method changes: the weights it trains, its optimizer and the files it leaves."""

from __future__ import annotations

from pathlib import Path

LORA, LORA_PLUS, DORA, QLORA, FULL = "lora", "loraplus", "dora", "qlora", "full"
NAMES = (LORA, LORA_PLUS, DORA, QLORA, FULL)
LORA_DROPOUT = 0.05
LORA_PLUS_RATIO = 16
WEIGHT_DECAY = 0.01
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
FULL_FILES = ("config.json", "model.safetensors")
ONE_FILE = "20GB"
PART_OF_THE_HEAD = "proportional"


def files(method: str) -> tuple[str, ...]:
    assert method in NAMES, f"unknown method {method!r}"
    return FULL_FILES if method == FULL else ADAPTER_FILES


def positions(folder: str):
    """The configuration of a model, with its real positions. LFM3 turns half of each head with the position,
    as llama.cpp does, and its file labels that in a way that transformers reads as the whole head."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(folder)
    for held in (getattr(config, "rope_parameters", None) or {}).values():
        if isinstance(held, dict) and held.get("partial_rotary_factor", 1.0) < 1:
            held["rope_type"] = PART_OF_THE_HEAD
    return config


def write_as_published(model, out: Path, *, original: str) -> None:
    """The weights with the label of the original file, the one that the converter to GGUF knows."""
    from transformers import AutoConfig

    model.config.rope_parameters = getattr(AutoConfig.from_pretrained(original), "rope_parameters", None)
    model.save_pretrained(out, max_shard_size=ONE_FILE)


def load(method: str, folder: str, *, device: str, bf16: bool):
    """The original weights, ready for this method. Full fine-tuning trains in 32 bits."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    config = positions(folder)
    if method == QLORA:
        squeezed = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False,
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float32,
        )
        return AutoModelForCausalLM.from_pretrained(
            folder, config=config, quantization_config=squeezed, device_map={"": device}
        )
    dtype = torch.bfloat16 if bf16 and method != FULL else torch.float32
    return AutoModelForCausalLM.from_pretrained(folder, config=config, dtype=dtype).to(device)


def untouched(method: str, model) -> list[str]:
    """DoRA divides by the size of each row of a layer, and LFM3 has layers with rows that are all zero."""
    if method != DORA:
        return []
    import torch

    return [
        name
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear) and bool((layer.weight.norm(dim=1) == 0).any())
    ]


def adapter(method: str, *, rank: int, modules: tuple[str, ...], untouched: list[str]):
    """Nothing for full fine-tuning, which has no adapter."""
    if method == FULL:
        return None
    from peft import LoraConfig

    return LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=LORA_DROPOUT,
        use_dora=method == DORA,
        task_type="CAUSAL_LM",
        target_modules=list(modules),
        exclude_modules=untouched or None,
    )


def go_on(method: str, model, folder: Path, *, rank: int):
    """The model with the add-on of a trained version, ready to learn further. The add-on keeps its shape."""
    from peft import PeftModel

    assert method == LORA, "only a version trained with LoRA learns further"
    found = PeftModel.from_pretrained(model, str(folder), is_trainable=True)
    size = found.peft_config["default"].r
    assert size == rank, f"this version has an add-on of rank {size}, and rank {rank} was approved"
    return found


def in_the_same_precision(base):
    """A trainer that goes on from a save with the number of bits it began with. QLoRA trains its add-on in
    16 bits, and peft loads every add-on in 32."""

    class SamePrecision(base):
        def _load_from_checkpoint(self, *given, **named):
            began = {name: held.dtype for name, held in self.model.named_parameters() if held.requires_grad}
            super()._load_from_checkpoint(*given, **named)
            learned = {name: held for name, held in self.model.named_parameters() if held.requires_grad}
            assert learned.keys() == began.keys(), "a save changes the values, never what is trained"
            for name, held in learned.items():
                held.data = held.data.to(began[name])

    return SamePrecision


def trainer_class(method: str, *, learning_rate: float, device: str):
    from trl import SFTTrainer

    usual = in_the_same_precision(SFTTrainer)
    if method not in (LORA_PLUS, FULL):
        return usual

    class WithOwnOptimizer(usual):
        def create_optimizer(self, model=None):
            import torch

            if method == LORA_PLUS:
                from peft.optimizers import create_loraplus_optimizer

                self.optimizer = create_loraplus_optimizer(
                    self.model, torch.optim.AdamW, lr=learning_rate, loraplus_lr_ratio=LORA_PLUS_RATIO
                )
                return self.optimizer
            if device != "cuda":
                return super().create_optimizer(model)
            from bitsandbytes.optim import AdamW8bit

            self.optimizer = AdamW8bit(
                [weight for weight in self.model.parameters() if weight.requires_grad],
                lr=learning_rate,
                weight_decay=WEIGHT_DECAY,
            )
            return self.optimizer

    return WithOwnOptimizer


def save(method: str, model, out: Path, *, original: str) -> None:
    import torch

    if method == FULL:
        write_as_published(model.to(torch.bfloat16), out, original=original)
    else:
        model.save_pretrained(out)
    missing = [name for name in files(method) if not (out / name).is_file()]
    assert not missing, f"the trained files lack {missing}"


def merged(method: str, *, original: str, trained: str):
    """The complete trained model in 16 bits, always on top of the exact original weights."""
    import torch
    from transformers import AutoModelForCausalLM

    config = positions(original)
    if method == FULL:
        return AutoModelForCausalLM.from_pretrained(trained, config=config, dtype=torch.bfloat16)
    from peft import PeftModel

    model = AutoModelForCausalLM.from_pretrained(original, config=config, dtype=torch.float32)
    return PeftModel.from_pretrained(model, trained).merge_and_unload().to(torch.bfloat16)
