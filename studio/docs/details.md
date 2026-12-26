# Studio, in detail

Start with the [README](../README.md).

## The page

| Place | What it shows |
| --- | --- |
| Home | What needs you now, the latest version against the best prompt, and a box to ask Claude |
| Data | The examples, by type, and the frozen tests |
| Training | The runs. Each has five parts: examples, price, training, score, next version |
| Answers | Every answer of a version next to another, mistakes first |
| Benchmark | Every version against every way to prompt the original, then the versions between them |
| Models | The model files on this Mac, a chat next to the original, and how each was trained |

## Command line

The same steps without the page:

```sh
cd studio/server
.venv/bin/studio run --examples 200 --gpu mac
.venv/bin/studio status
.venv/bin/studio stop <id>
.venv/bin/studio continue <id>
```

A run started in one place can be followed, stopped and resumed in the other. A training in progress goes on when the
studio is closed. The studio doesn't restart with the Mac.

## Where things run

| Step | Where | Cost |
| --- | --- | --- |
| Write examples, find false answers, propose | Claude, through `claude -p` | Your plan, with a limit shown first |
| Find copies of the tests, make the model file, score, chat | This Mac | Free |
| Train | This Mac or Modal, as you choose | Free, or the price you approve |

Training keeps the step with the lowest validation loss, and the page says which one. The last step is the other
choice, under Advanced. The training job never receives the tests, so it can't choose on them.

On this Mac, a job starts on mains from 25% of battery and stops at 15%. A Mac at full load can use more than its
charger gives, so scoring pauses at 12% and continues by itself at 20%. Every finished answer is kept.

## Training methods

You choose a method when you prepare a run, and can still change it before you approve the price. All five run on this
Mac and on Modal, and all give one GGUF file.

| Method | What it does | Learning rate at first |
| --- | --- | --- |
| LoRA | Trains a small add-on (rank 16) and leaves the model as it is | 0.0002 |
| LoRA+ | LoRA whose second half learns 16 times faster | 0.0001 |
| DoRA | LoRA that also learns how strong each change is, in about twice the time | 0.0002 |
| QLoRA | LoRA on a model squeezed to 4 bits, for the least memory | 0.0002 |
| Full fine-tuning | Changes every weight. It needs the most memory and can forget other skills | 0.00002 |

Noise (NEFTune) and the seed are settings of any method, under Advanced. Times and memory in the page come from your own
runs. Until there is one, the page says "about" and uses short tests.

To compare methods without teaching yourself the tests, score each version on the messages kept aside only
(`--without-tests`, or **Score it on** under Advanced). **Benchmark, Between versions** compares them, and one button
then shows the tests to the version you choose.

```sh
.venv/bin/studio run --examples 0 --method dora --without-tests
```

## How a model is judged

- The tests in `projects/<project>/tests/` are frozen. An example that repeats a test message, even in other words
  or in another language, is left out. The comparison runs on this Mac, and Claude never reads a test message.
- A second model guesses the meaning from the answer alone, without the message. An answer counts when it is only
  emoji and its meaning is right.
- The trained model is compared with the **best** way to use the original: prompt, forced emoji, examples and
  thinking. It is also compared with the best one that doesn't think, at a similar speed.
- Two set-ups are compared message by message. A gap is real when its 95% range excludes zero, otherwise the page
  says "could be chance". The size of gap that a test usually detects is only shown as help: it decides nothing.
- The more versions you compare, the more likely one wins by luck. The page says so from the second version.
- 200 general questions show whether the model lost other abilities. Both models first see the same 8 solved
  questions, so that neither loses points on the form of its answer. They say nothing about conversation or French.
- When the right answer is a number and the answer is one too, the two are compared exactly and the judge has no say.
  This holds for the tests and for the messages kept aside.
- In the factual topics of the messages kept aside (`exact` in `project.toml`), the wrong meanings come from the same
  topic, so that they are close.
- The reference answers that come with each test are judged too: they show the best score this judge can give.

### The rule that changed on 26 December 2026

At first the judge also decided about numbers. It accepted some wrong ones, such as 9️⃣ for 99. Since rule 2, a number
must be exactly the right one. **We decided this after seeing the results**, so here is its effect on every set-up. No
message and no saved answer changed. Only the harder test moves: on the first test every score stays the same.

| Set-up, harder test | Rule 1 | Rule 2 |
| --- | --- | --- |
| Examples, forced emoji, thinking (the best prompt) | 79.7% | 79.7% |
| Version 1, trained on this Mac | 73.3% | 72.0% |
| Version 2, trained on this Mac | 73.3% | 71.7% |
| Version 3, trained on Modal | 72.7% | 71.3% |
| Examples, forced emoji | 60.0% | 60.0% |
| Forced emoji | 57.3% | 57.0% |
| Prompt only | 41.7% | 41.7% |
| Original, no prompt | 2.0% | 2.0% |
| Reference answers | 97.7% | 97.7% |

It changes one verdict against the best prompt: version 3 is now really behind it (8.3 points, range 0.3 to 16.2). The
gaps of versions 1 and 2 could still be chance. Later versions only know rule 2.

The rule only compares two numbers. When a set-up answers a number question with other emoji, such as 🍎🍎🍎 for 3, the
judge still decides, and it can be generous: it accepted 🔢 for 99 from the best prompt. If only a right number or a
right count scored, the best prompt would get 77.3%, and version 3 could be level with it by chance. So its verdict is
at the edge.

Rule 2 is frozen. `rule_version` in `project.toml` names it, a test fails if the scoring code changes without a new
version, and scores made with two rules are never compared. The studio keeps the scores of rule 1 in its database.

## Money

- The studio never lets Modal jobs pass $15 in total, over all runs (`server/src/studio/limits.py`).
- Before a job starts, its worst case is reserved: the longest start, the longest run and the shutdown, at the full
  price of the GPU, processor and memory. A job that could pass the limit is refused.
- One GPU job at a time, no automatic retry, and a time limit that Modal itself enforces.
- If a stop can't be confirmed, the full reservation stays counted and new jobs are blocked.

The studio only counts its own jobs. Everything of the studio on Modal is named `llmlab-studio`.

## Claude

`claude -p` runs in an empty temporary folder, with no tools, settings, plugins or memory. It returns JSON that must
match a schema. To use another account, change the configuration folder in **Settings**. The account shown
there is read when the page opens and is not saved.

For its proposal, Claude gets the settings, the curves, the scores by kind of question, and failed answers from the
validation examples. It never starts anything.

### Ask Claude

Home and Training have a box: one question, one answer, and at most one button. The greatest cost is shown before you
send, $0.10 with Sonnet. When Claude has used $4 on this Mac, questions stop and a new version that needs Claude is
refused before anything is spent. A run you already approved keeps its own limit.

- Claude reads the settings, the curves, the scores by type and the failed answers kept aside from training. It never
  sees a test message, and a question that repeats one is refused.
- The button comes from a closed list and only opens a page, filled in when it is a new version. The server refuses
  anything else, so an answer can't start, spend, approve or delete.
- Nothing is remembered from one question to the next.

## Add a project

A project is a folder in `projects/`.

| File | Role |
| --- | --- |
| `project.toml` | Goal, writing instructions, topics, baselines, tests, judge, names of the scores, version of the scoring rule |
| `tests/*.jsonl` | Frozen tests: message, right meaning, three wrong ones, kind of message |
| `task.py` | `problems` checks one example, `notices` checks a set, `score` grades answers, `settled` compares two answers that need no judge |

`emoji/` also has the grammar for forced emoji and the Unicode emoji list.

## Change the look

Colours, type, spacing and motion are in `web/theme/tokens.css`, and the look of each part in `web/theme/studio.css`.
`web/theme/additions.css` holds the few rules that the design files don't cover. Pages only use the parts of
`web/components/` and hold no style.

The painting is drawn by `web/lib/paint.ts` from the curves of a real training, with the colours of
`web/theme/palettes.ts`. Without a version there is no painting. Set `--painting` to 0 in `tokens.css` to remove it.
