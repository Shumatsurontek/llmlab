---
name: review-literature
description: >
  Use when writing or extending the state of the art for one research axis under `research/axes/<nn>-<slug>/`.
  Do not use for adding a single paper to an existing axis — use `add-reference` instead — and do not use for
  designing a runnable experiment — use `new-experiment` instead.
allowed-tools: [Read, Write, Edit, Bash, WebSearch, Agent]
---

# Review literature for one axis

You own exactly one directory, `research/axes/<nn>-<slug>/`. Write nothing outside it.

## Preconditions
- You were given one axis directory and the matching section of `research/brief.original.md`.
  If the directory is owned by another running agent, **stop and report blocked**.
- Web search works. If it does not, **stop and report blocked**: never write references from memory alone.

## Bounds
- At most 12 papers, 4 repositories, 6 backlog experiments, 25 web searches.
- Reaching a bound is a reason to prioritise, not to exceed it. Say in your report what you left out.

## Steps
1. Read the axis section of `research/brief.original.md` and section 11 (method) and 13 (hardware tiers).
2. Search for the founding papers and the 2023–2026 advances. Prefer primary sources: the arXiv abstract page,
   the venue page, the official repository. Open the source before citing it.
3. Write `papers.toml`, `repos.toml`, `backlog.toml`, then `README.md`. Formats are below; they are checked.
4. Every technical claim in `README.md` carries a citation `[@key]` whose key exists in `papers.toml` or
   `repos.toml`. A claim you cannot source is written as an open question, not as a fact.
5. Run the verification commands.

## File formats

`papers.toml` — one `[[paper]]` per entry:
```toml
[[paper]]
key = "vaswani2017attention"   # lowercase, unique across the whole repo
title = "Attention Is All You Need"   # exact title, it is compared against the resolver
authors = ["Vaswani", "Shazeer", "Parmar"]
year = 2017
arxiv = "1706.03762"           # or doi = "10.xxxx/…", or url = "https://…" when neither exists
venue = "NeurIPS 2017"
kind = "foundational"          # foundational | recent | survey | controversy
priority = 1                   # 1 must read, 2 should read, 3 reference
why = "One sentence: what it established and why this lab needs it."
```

`repos.toml` — one `[[repo]]` per entry:
```toml
[[repo]]
key = "nanogpt"
url = "https://github.com/karpathy/nanoGPT"
license = "MIT"                # as stated in the repository, "unknown" if not found
openness = ["code", "training-code"]   # subset of: code, weights, training-code, data
why = "One sentence."
```

`backlog.toml` — one `[[experiment]]` per proposed experiment. The values below show the format only; they
are not measurements. The only measured throughput is in `experiments/core-byte-gpt-smoke/results.json`:
```toml
[[experiment]]
id = "tok-bpe-from-scratch"    # (core|data|tok|arch|opt|scale|rl|kern)-slug
hypothesis = "A falsifiable statement with a number in it."
tier = 0                       # 0 this Mac (M5 Max, 64 GB, MPS) · 1 one consumer GPU · 2 multi-GPU · 3 cloud
parameters = 850000
tokens = 16000000
memory_gb = 2.0
wall_hours = 0.1
cost_usd = 0.0
metric = "What is measured and against which baseline."
does_not_show = "What a positive result would still not establish, in particular about frontier scale."
```

`README.md` — exactly these sections, in this order:
`## Foundations` (the mathematics, with equations) · `## Founding papers` · `## Recent advances` ·
`## Competing approaches` · `## Known limits and controversies` · `## Experiments` (points at `backlog.toml`) ·
`## Reference implementations` · `## Metrics` · `## Skills required` · `## Compute and cost`.

## Result semantics
- A reference in `papers.toml` is **unverified** until `scripts/verify-refs` resolves it. You never write
  `refs.verified.json` yourself.
- Envelope numbers in `backlog.toml` are estimates. Say so; give the arithmetic in `README.md`.

## Never
- Do not invent an arXiv id, DOI, title, author or benchmark number. Missing is better than plausible.
- Do not present a small-scale demonstration as evidence about frontier-scale behaviour.
- Do not copy more than a short quotation from any source.
- Do not run training or timing code (why: on 2026-12-20 a survey agent timed optimizers on the accelerator
  outside the queue and quoted the numbers). A survey measures nothing; a number you need is a backlog entry.

## Verification
- `uv run python -m tools.repo_checks` — the `references` check must report no violation for your axis.
- Prove the sourcing, not the formatting: for three papers picked at random, the arXiv id opens the paper whose
  title is in `papers.toml`. Report which three you checked.
