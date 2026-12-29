# Paths in an ontology

Can a small model turn a question into a path of relations, which code then follows on a graph? Not reliably enough yet: once
trained, Qwen3 1.7B won 198 of 300 questions, for a bar of 255.

The model only writes the path. The code finds the answers, and gives the links that prove them:

```text
Which rooms hold the books picked by Ada?

chosen_by <- book
kept_in -> room
end: all
```

Everything is made up: the worlds, the names and the links.

| File | What it does |
| --- | --- |
| `ontology/worlds.py` | Reads a file of worlds, and fills one with made-up things and links |
| `ontology/questions.py` | Draws questions with one right set of answers. Taking a relation for a similar one gives other answers |
| `ontology/walker.py` | Reads the path that a model wrote, follows it, and gives the proof or says why there is none |
| `ontology/score.py` | A question is won when the answers are exactly right. Ranges for a score and for a gap |
| `ontology/test-questions.json` | The 300 questions of the test, their right answers, and the seed that rebuilds their graphs |
| `ontology/test-worlds.txt` | The worlds of the test |

**The 300 questions have been used once and are now public,** so they are no longer a fresh test for a model trained later.
Draw new ones from other worlds and another seed.

A GPT model, `gpt-6-luna`, wrote the worlds and the sentences, and code drew the questions. In the file, `clear` is false for
the 3 questions whose wording was judged unclear before any model answered. They count in the score.

`make check` runs the tests, and nothing in the studio uses this folder. To run them alone:

```sh
cd studio/server && uv run pytest ../studies/ontology-paths
```

[What it gave, and what it doesn't show](../../docs/results.md#reading-a-graph-training-helps-a-lot-and-misses-the-bar). The training data
and the scripts that trained and scored the models aren't here.
