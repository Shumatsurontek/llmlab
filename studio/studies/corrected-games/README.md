# Corrected games

Turns the crafting games where a model made a mistake into examples that show the way out. Code replays the model's calls,
finds a mistake, and lets a perfect player finish from there. A version trained on it reads the game up to that point, and learns
only the right calls.

- `corrections.py`: `corrected(book, task, calls)` gives one example, in the format that the studio's trainer takes, or
  nothing when the game has no mistake that can be put right.
- `test_corrections.py`: its tests, on made-up games. No model is needed. `make check` runs them.

It uses the rules of the game in `studio.games`, and nothing in the studio uses it. To run the tests alone:

```sh
cd studio/server && uv run pytest ../studies/corrected-games
```

[What it gave, and what it doesn't show](../../docs/results.md#learning-from-its-own-mistakes). The scripts that trained and
scored the versions aren't here.
