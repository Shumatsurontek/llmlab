# General checks

Every version answers the first one. You choose the others for a run, or add them later from its scores.

## General questions

`arc-easy.jsonl` holds the first 200 four-option questions of the ARC-Easy test split
([allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc), Clark et al., 2018), in another file format.
`arc-easy-shown.jsonl` holds 8 solved questions of the same dataset, shown to the model first.
Both files stay under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
They are school science questions, asked without the project's instructions.

Every question with four choices, here and below, is asked four times: its right answer stands once at each letter.

A clear fall after training means that the model scores lower on such questions. No fall doesn't prove that nothing was
lost: a small loss can go unseen, and the check covers no conversation, no writing, no reasoning in steps and no French.

## The checks you choose

| File | From | Asked | A right answer |
| --- | --- | --- | --- |
| `mmlu.jsonl` | [MMLU](https://huggingface.co/datasets/cais/mmlu), MIT | 200 questions in 57 subjects, after the 5 solved ones of `mmlu-shown.jsonl` | The letter |
| `belebele.jsonl` | [Belebele](https://huggingface.co/datasets/facebook/belebele), CC BY-SA 4.0 | 200 questions on short French texts, after the 3 solved ones of `belebele-shown.jsonl` | The letter |
| `gsm8k.jsonl` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k), MIT | 200 word problems | The last number |
| `ifeval.jsonl` | [IFEval](https://huggingface.co/datasets/google/IFEval), Apache 2.0 | 200 requests with rules that code can check | Every rule followed |

The questions were taken once, in the order of a fingerprint of their text, so nobody chose them, and they never change. For
IFEval, the requests for very long texts and those with a rule that code can't check surely (the language of the answer, the number
of sentences, capital letters) were left out before. They are short selections: a score here can't be
compared with a published one, only with the original model on the same questions. These datasets are public, so a model may have
seen some of the questions before.
