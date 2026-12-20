---
name: add-reference
description: >
  Use when adding a paper or repository to `research/axes/<nn>-<slug>/papers.toml` or `repos.toml`, or before
  citing a source with `[@key]` anywhere under `research/`. Do not use for a full axis survey — use
  `review-literature` instead.
allowed-tools: [Read, Edit, Bash, WebSearch]
---

# Add one reference

## Preconditions
- You have opened the primary source (arXiv abstract page, DOI landing page, or the repository itself).
  If you only have a secondary mention, **stop and report blocked** with the mention you found.
- The network is reachable for `scripts/verify-refs`. If not, **stop and report blocked**: an unresolved
  reference must not be cited.

## Steps
1. Pick a key: lowercase first-author surname + year + first title word, e.g. `hoffmann2022training`.
   Check it is unused: `grep -rn 'key = "<key>"' research/axes`.
2. Append the entry to the axis file, using the formats in `skills/review-literature/SKILL.md`.
   Copy the title exactly as published.
3. `scripts/verify-refs` — expected output for your key: `verified`.
4. Only then cite it as `[@key]`.

## Result semantics
- `verified` means the identifier resolves and the resolved title matches yours. It does **not** mean the claim
  you attach to the citation is in the paper: that is on you.
- `mismatch` means the identifier resolves to a different title: the id or the title is wrong.
- `not_found` means the identifier does not resolve.
- `manual` means the entry has only a URL, which the script cannot check against a title.

## Never
- Do not edit `refs.verified.json` by hand; `scripts/verify-refs` owns it.
- Do not keep a `mismatch` or `not_found` entry: fix it or delete it.

## Verification
- `scripts/verify-refs` reports your key as `verified` (or `manual` for URL-only entries).
- `uv run python -m tools.repo_checks` reports no violation for `references` and `references-verified`.
