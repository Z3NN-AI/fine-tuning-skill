# fine-tuning-skill

This is an agent skill (`SKILL.md` format) with **field-tested practices for LoRA fine-tuning of small LLMs**:
- what worked;
- what failed and how it was fixed;
- how it compares with Google's published fine-tuning guidance.

It comes from building **[BasicFinQwen v0.3 Multilingual](https://huggingface.co/Z3NN001/BasicFinQwen-v0.3-Multilingual)**. That is a Qwen3.5-4B fine-tuned to give verified finance answers in Spanish, English, French, German and Portuguese. It was trained in 3 h 20 min on one A100 for under 3 USD.

## What's inside

```
skills/lora-fine-tuning/
├── SKILL.md                          # the practices: when to fine-tune, hyperparameters, data, cloud runs, evaluation, export
└── references/
    ├── google-recommendations.md     # summary of gemma.ai/tuning (hyperparameter table, data and formatting advice)
    └── lessons-learned.md            # every mistake, its cause and its fix
```

## Install

**Claude Code** (personal skills):

```bash
git clone https://github.com/Z3NN-AI/fine-tuning-skill
cp -r fine-tuning-skill/skills/lora-fine-tuning ~/.claude/skills/
```

The skill loads automatically when you talk about fine-tuning, LoRA, SFT, synthetic datasets or renting a GPU for training.

**Other assistants:** the files are plain Markdown. Give `SKILL.md` to any model as instructions, or add it to your agent's skills folder.

## Highlights

- **Verify answers before training.** LLM judges miss wrong sources and wrong arithmetic.
- **About 17 phrasings per answer, always with the identical answer.** With 7 phrasings, the model only answered with its memorised card when the question matched training wording.
- **Replay general chat answered by the base model itself** to limit forgetting.
- **Vary fixed replies.** Identical refusals fire on unrelated questions.
- **A private exam that is never trained on.** Training-like tests overestimate the model.
- **Rent for network speed, not only GPU.** Packages, base model and checkpoints are tens of GB. On a slow host you pay GPU hours to wait for downloads, so check the speed and the bandwidth price.
- **Every cloud run stops itself**, with a deadline on the machine and on your computer, plus a watcher that alerts on any anomaly.
- **Serve memorised answers at temperature 0 with repetition penalty 1.0**, and check the end-of-turn token in `eos_token_id`.

Datasets are not included.

## License

Apache-2.0 · Author: Z3NN-AI
