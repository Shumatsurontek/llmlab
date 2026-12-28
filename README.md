# llmlab

Fine-tune a small language model from a page on your Mac, and see whether it beats a good prompt.

<p>
<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/images/dataset-light.webp">
  <img src="docs/images/dataset-dark.webp" alt="A public dataset opened in the studio: what a model would learn from it, the parts to keep, real rows, and the training time on this Mac.">
</picture>
</p>

Choose examples, train, then compare the result with the same model and its best prompt. One page covers the data, the
training, the tests, the model file and a chat.

## Start

```sh
git clone https://github.com/Shumatsurontek/llmlab.git
cd llmlab
make install
make start
```

You need a Mac with an Apple chip. The install downloads about 400 MB, once, and the page opens at
http://127.0.0.1:4600. `make stop` stops it.

To look around for free, without a model or an account, run `make start ARGS=--simulate`. Its training and scores are
made up.

## Does training help?

Sometimes. Four of the results so far, on questions the models never trained on:

| Task | Without training | Trained | What it shows |
| --- | --- | --- | --- |
| Crafting game with tools, Qwen3 1.7B | 5 of 60 games | **46 of 60** | A clear gain |
| French requests to actions, LFM3 1.7B | 22.7% | **60.5% and 58.2%** | A clear gain, 14 times faster |
| Questions to SQL, Qwen3 1.7B | 61.8% | 63.5% and 64.7% | Too close to tell, 19 times faster |
| Answers in emoji only, LFM3 1.7B | **80%** | 71% | The prompt wins, but is about 70 times slower |

"Without training" is the same model with its best prompt. In the game, both models see two solved games first.

The game and emoji rows are one training each, the French and SQL rows are two. The game passed the bar set before it,
45, by a single game, and the trained model still loses most of the deepest recipes. The SQL trainings also cost
arithmetic: five of six lost 13 to 42 points. The French trainings cost about 5 points in school science.
[Every result, with its likely range](studio/docs/results.md).

![The same crafting game played twice. The original model repeats a refused move and stops; the trained one makes every item and wins in 8 turns.](docs/images/crafting-game.webp)

The studio replays a game turn by turn. This trained model was made outside the studio: it wins 65 of 73 games, against 4
for the original with its best prompt.

## What you can do

- **Bring examples:** a public dataset from Hugging Face, your own files and past conversations, or examples that Claude
  writes. You see real rows and approve them before any training.
- **Train** LFM3 1.7B, LFM2.5 1.2B, Qwen3 0.6B or Qwen3 1.7B, with five methods. It's free on your Mac. At Modal, you
  approve the highest price first.
- **Compare** each version with the best prompt of the same model, and see what it lost on other tasks.
- **Use it** in a chat next to the original, or as one GGUF file that works in other apps.

![LFM3 1.7B and Qwen3 1.7B side by side: their blocks, what each block looks back at, and where the training would change them.](docs/images/inside-the-model.webp)

Before you train, you can compare how two models are built and see which parts the training would change.

## What you need for a real training

- `llama-server`, from llama.cpp or LM Studio.
- The model you train: 1.5 to 4.1 GB, downloaded at the first run.
- Optional: Claude Code, to write examples, propose the next version and answer as Saphira, the assistant in the page.
- Optional: a Modal account, to train there instead of on your Mac.
- For emoji and free text only: a 27B model that judges the answers.

## What leaves your Mac

- **Hugging Face** gets your searches, and the datasets and models you open.
- **Claude** gets what you write to it, the examples it writes or checks, the scores, and messages kept aside from
  training. Never the text of the conversations or files you bring.
- **Modal** gets the examples of a training you approved there, with the messages kept aside from training. Never the
  tests, nor the conversations or files you bring.

Everything else stays in `~/.llmlab-studio`.

## Limits

- Training teaches a form, not facts, and can cost abilities elsewhere. After one full fine-tuning, a model fell from 73%
  to 31% on general questions.
- Private details are masked in your conversations, but not all of them: 31 names of 41 on made-up messages. Read a few
  before you train.
- The studio is for one person on one Mac. It has no accounts, so don't expose it.
- LFM3 and LFM2.5 allow commercial use only below $10 million of yearly revenue. This also covers what you train from them.

[The studio's guide](studio/README.md) has the costs and the licences, and [the details](studio/docs/details.md) cover the
methods, the command line and how to add a use case.

## The research lab

The repository is also a personal lab for learning to build language models from scratch in PyTorch, on one Mac:
pretraining data, tokenizers, architectures, optimizers, scaling laws, post-training and kernels.

Each experiment states the number it expects before it runs. Results are never edited, comparisons use several seeds, and
failed hypotheses are recorded as failed. They come from small models on a small corpus: they show mechanisms, not
frontier performance.

- [The programme](research/PROGRAM.md) and [the roadmap](research/ROADMAP.md): what has been run, and what comes next.
- [Experiments](experiments): one folder for each hypothesis, with its result and what it doesn't show.
- [Architecture](docs/ARCHITECTURE.md), and [the rules](AGENTS.md) that let many coding agents work here in parallel.
- `uv run llmlab index` lists the experiments. `make check` runs every test, and needs `gitleaks`:
  `brew install gitleaks`.

Issues and pull requests are welcome. The code is under the [MIT licence](LICENSE).
