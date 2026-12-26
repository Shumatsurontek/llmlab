# General check

`arc-easy.jsonl` holds the first 200 four-option questions of the ARC-Easy test split
([allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc), Clark et al., 2018), in another file format.
`arc-easy-shown.jsonl` holds 8 solved questions of the same dataset, shown to the model first.
Both files stay under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
They are school science questions, asked without the project's instructions.

A clear fall after training means the model lost some general ability. No fall doesn't prove the opposite:
the check covers no conversation, no writing, no reasoning in steps and no French.
