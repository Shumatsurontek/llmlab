# Notices

What the studio contains or installs that others made.

| What | Where | Licence |
| --- | --- | --- |
| Unicode emoji list 18.0, © Unicode, Inc. | `server/src/studio/forms/emoji-test.txt`, unchanged. `projects/emoji/emoji.gbnf` is made from it | [Unicode License v3](server/src/studio/forms/UNICODE-LICENSE.txt) |
| [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc), Clark et al., 2018, Allen Institute for AI | `projects/checks/*.jsonl`: a selection of its questions, in another file format | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), which these files keep |
| [Belebele](https://huggingface.co/datasets/facebook/belebele), Bandarkar et al., 2023, Meta | `projects/checks/belebele*.jsonl`: a selection of its French questions, in another file format | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), which these files keep |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k), Cobbe et al., 2021, © OpenAI | `projects/checks/gsm8k.jsonl`: a selection of its test questions, in another file format | [MIT](projects/checks/MIT-LICENSES.txt) |
| [MMLU](https://huggingface.co/datasets/cais/mmlu), Hendrycks et al., 2021, © Dan Hendrycks | `projects/checks/mmlu*.jsonl`: a selection of its test questions, in another file format | [MIT](projects/checks/MIT-LICENSES.txt) |
| [IFEval](https://huggingface.co/datasets/google/IFEval), Zhou et al., 2023, Google | `projects/checks/ifeval.jsonl`: a selection of its requests, in another file format. The code that checks them is ours | [Apache 2.0](projects/checks/APACHE-LICENSE-2.0.txt) |
| [TextCraft-Synth](https://huggingface.co/datasets/apurvaga/textcraft-synth), 2025, © Apurva Gandhi | `projects/crafting/recipes.json` and `tasks.jsonl`: its recipes and 73 of its tasks, in another file format. The code that plays them is ours | [MIT](projects/crafting/MIT-LICENSE.txt) |
| Instrument Sans and Geist Mono | Installed by `pnpm`, not in this repository | SIL Open Font License 1.1 |
| Lucide icons | Installed by `pnpm`, not in this repository | ISC |
| llama.cpp converter | Fetched when a model file is made | MIT |

Models are downloaded from Hugging Face when you use them, under the licence shown next to each one in the page. The judge
is [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B), in the [GGUF file made by
Unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), both under Apache 2.0.

Apart from these selections of questions and games, no dataset is copied here. Those you import stay on your Mac, under the licence
that the page shows before the import.

Tool calls after a tool result were tried on real conversations from
[Taskmaster-3](https://github.com/google-research-datasets/Taskmaster/tree/master/TM-3-2020), by Bill Byrne, Karthik
Krishnamoorthi, Saravanan Ganesh and Google LLC, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are not
in this repository.
