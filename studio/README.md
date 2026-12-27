# Studio

Fine-tune a small model from a local page: examples, training, tests, model file and chat, in one place.

From the root of the repository, on a Mac with an Apple chip:

```sh
make install
make start
```

The install downloads about 400 MB, once. The page then opens by itself, at http://127.0.0.1:4600. If `uv`, `pnpm` or `node` is missing, the command says how to install it.

**To try it for free, without a model or an account:** `make start ARGS=--simulate`. Examples, training and scores are made
up. It never calls Claude or Modal, and keeps its data apart.

For real runs, the studio also needs:

- `llama-server`, from llama.cpp or LM Studio.
- Claude Code, signed in, if Claude writes the examples.
- The model you train (1.5 to 4.1 GB), and the judge that scores answers, a 27B model. The page gives the command to
  download it.
- For Modal only: an account, connected with `uvx modal token new`.

The studio keeps running when you close the terminal. `make stop` stops it, and `make stop ARGS=--simulate` stops a
simulation. Data and the log are in `~/.llmlab-studio`, or in the folder that `STUDIO_HOME` names.

`STUDIO_HOME=<a copy of your data> make start ARGS="--preview --port 4610"` opens a copy where Claude, Modal and training
are off, to look around without spending or slowing your studio. A line at the top says so on every page.

## What it does

Claude writes examples → automatic checks → **you approve them** → **you approve the price** → training on your Mac or
on Modal → GGUF file → scores → comparison with the original → Claude proposes the next version

A **version** is a trained model. A **run** is what makes it. Two use cases come with the studio: a model that answers
only with emoji, and one that turns a message into a tool call. You can make others from a sentence, from a public
dataset or from your own conversations.

The rest of this repository is written from scratch. The studio is not: it uses existing libraries, has its own
dependencies, and changes nothing outside `studio/`.

## A sentence

**New use case**, at the bottom left, then **Write examples with Claude**: say what your model should learn to do. Claude
reads your sentence and proposes labels or tool calls, six solved messages, and one doubtful message that you decide: your
answer becomes a rule.

- Nothing else is written until you click, with the highest price shown. Then Claude writes the examples, and a test in other
  situations. You read the whole test, because its answers decide every score.
- The same author writes both, so real messages may score lower. You can add your own to the test: they never go to
  Anthropic or to Modal, because the tests are scored on this Mac.
- A sentence gives labels or calls. Free answers are learned from a dataset or from your past conversations.

## Free answers, scored by a judge you check

When answers are free text, a 27B model on this Mac reads each one with your rules, one to six short sentences. An answer
counts when it follows them all. The first rule is there from the start: it says the same thing as the right answer.

- **You check the judge on 20 answers** before you trust it: would you send this one? You see its opinion at the end. It
  needs 17 of 20. Below that, nothing can be started, resumed or scored with these rules.
- Ten of the 20 passed and ten didn't, so the count checks the judge. It isn't its accuracy on ordinary answers.
- **After a rule changes**, it reads the same answers again, then you check 10 new ones, and it needs 9.
- Rules that lose a check stop scoring and can't come back in another order. A changed rule needs a new check before it is
  used.
- A run can start without a first check, as long as no check was refused. Each score then says that the judge isn't
  checked yet.
- If versions already have scores, the judge reads their saved answers again, and all the scores change together.

## Changing many examples

**Data, Change the data** shows what the next run would learn from. Say what to change, for example "leave out the messages with a
placeholder" or "at most 60 of each type".

- Claude turns your sentence into steps from a closed list: leave out, replace, limit each type, keep a number. A program
  carries them out, so nothing is rewritten behind your back.
- You see the examples before and after, and how many are left. One click applies it, and another one undoes it.
- Sets that already trained a version never change, and the tests are never touched.

## A public dataset

The box of **New use case** searches Hugging Face or opens an address. The page also shows ten datasets to start from, by
what a model learns: sort, extract, answer, call tools or write. Saphira can search with words for your task. Before any
import, one page shows six real rows, what a model would learn from them, how many examples each label has, what to watch
for, and the licence.

- Hugging Face only compares your words with the names of datasets. So the studio also tries fewer words, English ones and
  the language you name, and says which. These lists are in `hub_words.py`: no model reads your search.
- When a dataset has several parts, often one per language, you choose one before anything is read or imported.
- It reads up to 4,000 rows to learn from, and takes the test from the part that the authors kept for one.
- Code scores labels (50 at most), numbers and tool calls. A judge on this Mac scores free answers.
- No Hugging Face account, so a dataset behind terms can't be opened. No program that comes with a dataset ever runs.
- The sentence about a licence is a summary, not legal advice. A copy can carry another licence than its original: the
  studio says so for the ones it knows, in `licences.py`.

## Your own file

**New use case, Add a file** takes a table of messages and answers, in CSV, JSONL or Parquet. You see some of its rows and
what a model would learn from them before you take them. Like your conversations, it stays on this Mac: training runs here
only, and Claude never reads it.

## Your own conversations

**New use case, Use your conversations** reads chat messages in JSONL (OpenAI or Anthropic shapes),
LangSmith exports, session files of Claude Code and Codex, and tables in CSV with a question and an answer. It masks the private details it finds, sets a test
aside and makes the use case.

- These conversations stay on your Mac: they never go to Claude or to Modal, and training runs here only.
- **Masking misses some names.** On 41 names in made-up messages it found 31, and a name that stands alone, as a whole
  answer, can be missed too. Read a few conversations before you train.
- It can learn tool calls and short labels, which code can score, and free answers, which a judge scores.
- OpenAI, Anthropic and Google limit training on their models' answers. The page names the terms that apply to your files.

## Saphira

Saphira, the squirrel, answers questions about your versions, scores and settings, and can fill in the form of the next
run, with a reason for each setting. After a run, she shows what the version gained and what it lost. She runs on Claude.
She never starts, spends, approves or deletes anything. She never sees a test message or a test score by type, because a
frozen test must not choose settings or examples.

## Side by side

On the page of a new version, choose Modal, then **Side by side**: two or three methods train at the same time on the same
examples. You approve one price for all, compare them on the messages kept aside, and keep one. Only that one takes the
tests. [How they are compared](docs/details.md#money).

## Inside the model

**Models, Inside the model** shows what a training changed. Move a line over the blocks: those on one side keep their
training, the others are the original again, and each point is a real run on the messages kept aside. The right answer
and the agreed way to write it are two scores. It can't tell which blocks to train.
**Activations**, beside it, shows what goes through each block before and after the training, token by token.
[How it is measured](docs/details.md#inside-the-model).

## Agents that talk together

**Agents** gives each of your models a name, an animal and a color, the originals too, and you can write its character.
Choose two to four of them and a subject, and watch them talk in one shared thread, live. They keep talking when the page is
closed. After about 50 messages, small models often go in circles and believe facts they invented. So they stop there,
and you can let them go on. A model speaks the way it was trained: one that learned emoji only has emoji, so keep two or three originals in
the group, because they have words. The studio nudges each speaker and shows what it asked. It is free, on your Mac.
[How they talk](docs/details.md#agents-that-talk-together).

## An agent that learned a game

**New use case, Crafting game** shows what training can teach a small agent: 65 of 73 games won, against 4 with the best
prompt of the same model. Watch both play the same game, turn by turn, and see where the trained one still loses. It learned
this one game by copying a perfect player, and it isn't a better agent in general. You can't train on whole games in the
studio yet. [What it shows](docs/details.md#a-game-with-tools).

## What it costs

- **On your Mac: free.** Training, model file and scores took 7 to 18 minutes per version on an M5 Max.
- **On Modal: $0.05** for one training of LFM3 1.7B with LoRA, $0.16 for a full fine-tuning of LFM2.5 1.2B. The page
  shows the price first, and nothing starts without your click. The studio refuses any job that could pass $15 in total,
  runs one GPU job at a time, or up to three that you compare side by side, and never retries by itself.
- **Each copy of the studio counts its own $15.** A copy refuses to send while another one has a training at Modal, and
  that is all it knows of it: two copies can spend $30 in turn, and it sees one Modal environment only. Only a
  **Workspace budget** set at https://modal.com/settings/usage limits the whole account.
- **The guard at Modal** is there to end a machine that keeps crashing. It has run once for real, on 27 December 2026: it
  sent one training, and the stop turned the machine off.
- **Not proven at Modal yet:** a machine that crashes while it starts, early stopping, going on from a saved step, and
  several trainings at the same time.
  They have worked on this Mac or in tests, never on a real Modal machine.
- **Claude uses your plan,** counted at API prices: about $0.90 to write and check 500 examples. Above $10 in total,
  the studio refuses new questions and new versions that need Claude.

## Results on emoji: the best prompt still wins

On 150 harder messages that no version was trained on. An answer counts when it is only emoji and has the right meaning.

| Set-up | Score | Likely between | Per answer |
| --- | --- | --- | --- |
| LFM3 1.7B, best prompt: examples, forced emoji, thinking | **80%** | 72% and 85% | 2.49 s |
| LFM3 1.7B, trained on 845 examples (version 3) | **71%** | 64% and 78% | 0.04 s |
| LFM2.5 1.2B, trained on 1,291 examples (version 18) | **71%** | 63% and 78% | 0.03 s |
| Qwen3 1.7B, trained on 1,376 examples (version 19) | 65% | 57% and 72% | 0.02 s |
| Qwen3 0.6B, trained on 1,250 examples (version 4) | 63% | 55% and 70% | 0.01 s |
| LFM3 1.7B, best prompt without thinking | 60% | 52% and 68% | 0.34 s |
| LFM2.5 1.2B, best prompt: examples, forced emoji | 56% | 48% and 64% | 0.08 s |
| Qwen3 1.7B, best prompt: examples, forced emoji | 53% | 45% and 60% | 0.10 s |
| Qwen3 0.6B, best prompt: examples, forced emoji, thinking | 41% | 33% and 49% | 0.30 s |

- On LFM3, training loses to the best prompt by 8 points (range 0.3 to 16), a gap at the edge of what this test can
  show. It answers about 70 times faster. Two other versions, at 72%, are too close to call.
- On the three others, training beats the best prompt of the same model: by 22 points on Qwen3 0.6B (range 13 to 31), 15
  on LFM2.5 1.2B (range 6 to 23) and 12 on Qwen3 1.7B (range 2 to 22).
- **The scores of versions 18 and 19 may be flattered.** 41 of the examples of each, and the settings of version 18, come
  from a proposal of Claude that had read scores by type on these tests. We found this on 27 December 2026: Claude and
  Saphira now only read the messages kept aside, and the studio refuses the older proposals. So the 17 points that version
  18 gained over version 5 don't prove that the proposals help.
- No training method did better than LoRA: over three trainings each, QLoRA and LoRA+ are too close to call. DoRA and
  full fine-tuning were tried once on LFM3. These were compared on messages kept aside, not on the tests.
- Training teaches the form, not the knowledge. Facts stay the weak point.

**The scoring rule changed after we saw the results.** On 26 December 2026 we found that the judge accepted some wrong
numbers, such as 9️⃣ for 99. A number must now be exactly the right one, for every set-up. This lowered the trained
versions by 1 to 2 points, left the best prompt at 80%, and turned version 3 from "too close to call" into a real loss.
The scores of that day under both rules are in [the details](docs/details.md#the-rule-that-changed-on-26-december-2026).

## Results on tool calls: a gain, and what it can cost

One message in, one call out, among 7 tools. 120 frozen messages, compared by code. A call counts when every value is
right. One training of LFM3 1.7B with LoRA on the 1,000 examples in this repository, 10 minutes on the Mac.

| Set-up | Score | Likely between | Valid call | Right content, in any form | Per answer |
| --- | --- | --- | --- | --- | --- |
| Trained | **95%** | 90% and 98% | 100% | 95% | 0.07 s |
| Best prompt: examples, forced format, thinking | 90% | 83% and 94% | 100% | 90% | 0.68 s |
| Best prompt without thinking | 81% | 73% and 87% | 100% | 81% | 0.11 s |
| Prompt only | 27% | 20% and 35% | 34% | 62% | 0.11 s |

- Against the best prompt, the gap is 5 points (range -1 to 11): it could be chance. The training answers 10 times faster.
- Against the best prompt without thinking, it is 14 points (range 7 to 21), a real gain.
- With the prompt only, the form hides what the model can do: 27% of calls score, but 62% have the right content. Against
  it, half of the 68 points gained are form. The content still rises by 33 points (range 24 to 42).
- **A full fine-tuning can forget the rest.** On Qwen3 0.6B it reached 81%, against 67% for the best prompt (gap 14
  points, range 4 to 24). On 200 general questions the same model fell from 73% to 31%, where guessing gives 25%. The
  LoRA version of LFM3 shows no sure loss. Models and methods differ, so this doesn't prove that the method is the cause.
- An AI assistant wrote the test and the patterns behind the examples. This says nothing about long lists of tools or real
  traffic.

## Limits

- The results above are for two use cases, on short tests, in English and French. A gap under about 14 points can go
  unseen on the harder emoji test.
- A model judges the meaning, from the emoji alone. It gives 98% to the reference answers, so it is good but not perfect.
- Each row is one training. Another seed can move a score by a few points.
- Only a Mac with an Apple chip was tried. The page listens on 127.0.0.1 and has no accounts: don't expose it.
- The tests are public, so a model trained on this repository may already know them.

## Licences

The code is under the repository's MIT licence. Models are not included and keep their own licence. **LFM3 and LFM2.5
(LFM Open License 1.0) allow commercial use only below $10 million of yearly revenue**, and this also covers a version
you train from them. Qwen3 and the judge, Qwen3.8 27B, are under Apache 2.0. A dataset that you import keeps its own
licence, shown before the import. Data and fonts are listed in [NOTICES.md](NOTICES.md).

## More

[Details](docs/details.md): the pages, the command line, the training methods, how scores and gaps are judged, what
Claude can read, how traces are read, how to add a use case and change the look.

`make check` runs all the tests, the types and the build. It also needs `gitleaks`: `brew install gitleaks`. The tests use the simulated trainer and can't reach Modal or
Claude. The server's tests share up to 8 processes. To look for a fault in a single one, run
`cd studio/server && uv run --frozen pytest`, with the name of a file or a test after it if you want.
