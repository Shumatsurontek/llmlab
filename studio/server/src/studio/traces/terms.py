"""What each provider says about training on its models' answers. Read on 26 December 2026."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass

READ_ON = "2026-12-26"


@dataclass(frozen=True, kw_only=True)
class Terms:
    provider: str
    models: str
    line: str
    quote: str
    link: str


KNOWN = (
    Terms(
        provider="OpenAI",
        models=r"gpt|chatgpt|codex|davinci|^o\d",
        line="OpenAI does not allow training a model that competes with it on these answers.",
        quote="Use Output to develop models that compete with OpenAI.",
        link="https://openai.com/policies/row-terms-of-use/",
    ),
    Terms(
        provider="Anthropic",
        models=r"claude",
        line="Anthropic does not allow training a competing model with its services, "
        "and its terms for personal accounts name any model.",
        quote="To develop any products or services that compete with our Services, including to develop or "
        "train any artificial intelligence or machine learning algorithms or models or resell the Services.",
        link="https://www.anthropic.com/legal/consumer-terms",
    ),
    Terms(
        provider="Google",
        models=r"gemini",
        line="Google does not allow developing a model that competes with Gemini with its services.",
        quote="You may not use the Services to develop models that compete with the Services "
        "(e.g., Gemini API or Google AI Studio).",
        link="https://ai.google.dev/gemini-api/terms",
    ),
)


def of(written_by: Counter) -> list[dict]:
    """The terms of the providers whose models wrote these answers, with how many conversations each."""
    found = []
    for terms in KNOWN:
        count = sum(
            n
            for model, n in written_by.items()
            if re.search(terms.models, model.split("/")[-1], re.IGNORECASE)
        )
        if count:
            shown = {name: value for name, value in asdict(terms).items() if name != "models"}
            found.append({**shown, "conversations": count, "read_on": READ_ON})
    return found
