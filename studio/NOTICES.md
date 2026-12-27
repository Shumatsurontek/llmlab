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
| [Spider](https://huggingface.co/datasets/EuricoGVP/spider_sql_complete), Yu et al., 2018 | `projects/sql/`: 4,000 of its questions to learn from, 972 to test, and 165 small databases, in another file format. `make.py` says how they were made | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), which these files keep |
| [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive), FitzGerald et al., 2022, Amazon | `projects/french-requests/`: 4,000 of its French requests to learn from and 1,000 to test, in another file format. `make.py` says how they were made | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Instrument Sans and Geist Mono | Installed by `pnpm`, not in this repository | SIL Open Font License 1.1 |
| Lucide icons | Installed by `pnpm`, not in this repository | ISC |
| llama.cpp converter | Fetched when a model file is made | MIT |

Models are downloaded from Hugging Face when you use them, under the licence shown next to each one in the page. The judge
is [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B), in the [GGUF file made by
Unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), both under Apache 2.0.

`server/src/studio/bring/chosen.json` quotes one row of each dataset that the import page offers, with the counts of its
labels. Each row keeps the licence that its page on Hugging Face gave on 27 December 2026. The personal details in the
Gretel row are made up by its authors.

- [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), Bitext: [CDLA Sharing 1.0](https://cdla.dev/sharing-1-0/)
- [MASSIVE, scenarios](https://huggingface.co/datasets/mteb/amazon_massive_scenario), MTEB: Apache 2.0. The original, by Amazon, is under [CC BY 4.0](https://github.com/alexa/massive/blob/main/NOTICE.md)
- [Gretel PII masking](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1), Gretel: Apache 2.0
- [NuNER](https://huggingface.co/datasets/numind/NuNER), NuMind: MIT
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k), OpenAI: MIT
- [BoolQ](https://huggingface.co/datasets/google/boolq), Google: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- [APIGen function calling](https://huggingface.co/datasets/argilla/apigen-function-calling), Argilla: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [When2Call](https://huggingface.co/datasets/nvidia/When2Call), NVIDIA: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [CoEdIT](https://huggingface.co/datasets/grammarly/coedit), Grammarly: Apache 2.0
- [Synthetic text to SQL](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql), Gretel: Apache 2.0

Apart from these rows and these selections of questions and games, no dataset is copied here. Those you import stay on your Mac, under
their own licence: read it on their page at Hugging Face before you take rows.

Tool calls after a tool result were tried on real conversations from
[Taskmaster-3](https://github.com/google-research-datasets/Taskmaster/tree/master/TM-3-2020), by Bill Byrne, Karthik
Krishnamoorthi, Saravanan Ganesh and Google LLC, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are not
in this repository.
