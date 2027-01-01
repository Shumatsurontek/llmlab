# Studio

Fine-tune a small language model from a page on your Mac: the examples, the training, the tests, the model file and a
chat, in one place. You need a Mac with an Apple chip.

From the root of the repository:

```sh
make install
make start
```

The install downloads about 400 MB, once. The page opens by itself, at http://127.0.0.1:4600. If `uv`, `pnpm` or `node`
is missing, the command says how to install it. The studio keeps running when you close the terminal: `make stop` stops it.

**To try it for free, without a model or an account:** `make start ARGS=--simulate`. Training and scores are made up,
Claude and Modal are never called, and its data stays apart. `make stop ARGS=--simulate` stops it.

For real runs, you also need:

- `llama-server`, from llama.cpp or LM Studio.
- The model you train: 1.5 to 4.1 GB, downloaded at the first run.
- Claude Code, signed in, only for what Claude does: write examples, propose the next version and answer as Saphira.
- A 27B model that judges answers, only for emoji and free text. The page gives the command to download it.
- A Modal account, only to train there: `uvx modal token new`.

## What you can do

Examples → **you approve them** → **you approve the price** → training → model file → scores → comparison with the
original

A **version** is a trained model. A **run** is what makes it.

| To | Where | What happens |
| --- | --- | --- |
| Start from a public dataset | New use case | Search Hugging Face, or open one of its trending datasets. Before you take anything, you see real rows and what a model would learn from them. When its columns allow it, you choose which rows to keep |
| Start from your own data | New use case | A file of messages and answers, or your past conversations. They stay on this Mac |
| Have Claude write examples | New use case | You say what the model should learn. You approve the highest price, then the examples and the test |
| Try a known benchmark | New use case | Questions to SQL, or requests in French to actions: see where your model starts and what close models reached |
| Compare models before training | Training, **Inside the model** | How each of the four models is built, the memory it needs, and what the training would change |
| Train | Training | Five methods, free on this Mac or paid at Modal. Up to three side by side at Modal |
| See what was gained and lost | Benchmark | A version against the best prompt of the same model, and what it lost elsewhere |
| Use it | Models | A chat next to the original, and one GGUF file that works in other apps |
| Watch models talk | Agents | Two to four of your models in one conversation |
| See an agent that learned a game | **Crafting game**, in the list at the top left | It wins 65 of 73 games, against 4 with the best prompt. You can train your own, then let it [learn from its mistakes](docs/details.md#learn-from-its-mistakes) |

**Saphira**, the squirrel, answers questions about your versions and can fill in the next run. She runs on Claude, and
never starts, spends, approves or deletes anything.

## What it doesn't do

- **It doesn't always beat a good prompt.** On emoji, training LFM3 1.7B gets 71% where its best prompt gets 80%. On the
  three other models training wins, but two of these scores may be flattered. On tool calls, 95% against 90% could be
  chance. [Every result](docs/results.md).
- **It doesn't teach facts.** Training teaches a form, and can cost abilities elsewhere: after one full fine-tuning, a model
  fell from 73% to 31% on general questions. LoRA did it too: five of six trainings on SQL lost 13 to 42 points in
  arithmetic.
- **It doesn't hide every name.** It masks the private details of your conversations, but on made-up messages it found 31 names
  of 41. Read a few conversations before you train.
- **It doesn't limit your Modal account.** Each copy of the studio stops at its own $15. Only a **Workspace budget**, set at
  https://modal.com/settings/usage, limits the whole account.
- **It isn't made to be shared.** The page has no accounts and only answers on this Mac: don't expose it.
- It trains four models, on text only: LFM3 1.7B, LFM2.5 1.2B, Qwen3 0.6B and Qwen3 1.7B.

## What leaves this Mac

- **Hugging Face** gets what you search and the datasets and models you open. **New use case** also asks it for the list of
  trending datasets, at most every 6 hours.
- **Claude** gets what you write to it, the examples it writes or checks, and the scores and the messages kept aside from
  training. It never reads a test afterwards, nor the text of the conversations or files that you bring.
- **Modal** gets the examples of the training you approved. Never the tests, nor the conversations or files that you bring.

Everything else is in `~/.llmlab-studio`, or in the folder that `STUDIO_HOME` names.

## What it costs

Measured on the studio's own runs, on 26 and 27 December 2026.

- **On this Mac: free.** On an M5 Max, six trainings of LFM3 1.7B with LoRA on 845 examples took between 4.7 and 7.5
  minutes each. For the first version of each model, the scores took 10 to 18 minutes more, because the original and its
  prompts are scored too.
- **At Modal:** $0.05 for the same training, and $0.16 for a full fine-tuning of LFM2.5 1.2B, at Modal's listed
  prices. The page shows the highest price first, and nothing starts without your click. [How the money is guarded](docs/details.md#money).
- **Claude uses your plan.** Counted at API prices, the first version on emoji used $1.74 in all. At $10 in
  total, the studio refuses new questions and new versions that need Claude.

## Licences

The code is under the repository's MIT licence. Models are not included and keep their own. **LFM3 and LFM2.5 (LFM Open
License 1.0) allow commercial use only below $10 million of yearly revenue**, and this also covers a version you train from
them. Qwen3 and the judge, Qwen3.8 27B, are under Apache 2.0. A dataset keeps its own licence: read it on
its page at Hugging Face before you take rows. The studio repeats it on the **Data** page. Data and fonts are listed in [NOTICES.md](NOTICES.md).

## More

- [Results](docs/results.md): every score, with its likely range and what it doesn't prove.
- [Details](docs/details.md): the pages, the command line, the methods, the judge, the money, private details, and how
  to add a use case.
- [Studies](studies): the code behind two of the results, corrected games and paths in an ontology. They stay as they
  were measured: the studio has its own code for the first.
- `make check` runs all the tests, the types and the build. It also needs `gitleaks`: `brew install gitleaks`.
