# Google's fine-tuning guidance (summary)

This summarises [gemma.ai/tuning](https://gemma.ai/tuning/), mainly its [best practices](https://gemma.ai/tuning/best-practices/) and [dataset formatting](https://gemma.ai/tuning/datasets-formatting/) pages, as read in November 2026. They were written for Gemma 4, but most of the advice applies to any LLM. Read the original pages for full detail.

## Stages and methods
- The stages are continued pre-training (raw domain text, with about 10 % replay), SFT (prompt/response pairs) and RL (preference pairs or verifiable rewards). You rarely need all of them.
- Start SFT from the instruction-tuned checkpoint. A pre-trained checkpoint only makes sense for continued pre-training or a custom chat format, and it needs a lot of compute.
- The methods:
  - **RAG** leaves the weights untouched.
  - **LoRA** trains about 1-2 % of the parameters.
  - **QLoRA** is LoRA on a 4-bit frozen base.
  - **Full fine-tuning** trains all the weights.

## Starting hyperparameters
| | LoRA/QLoRA SFT | Full SFT | Continued pre-training | Preference opt. | Verifiable rewards |
|---|---|---|---|---|---|
| Learning rate | 1e-4 – 2e-4 | 1e-5 – 2e-5 | 5e-5 LoRA / 1e-5 full | 5e-6 – 1e-4 LoRA / 5e-7 full | 5e-6 – 1.5e-4 LoRA / 1e-6 full |
| Effective batch | 16-32 | 32-64 | 64-256 (packed) | 16-32 pairs | 16-64 (4-8 generations) |
| Schedule / warmup | cosine / 3-5 % | cosine / 5-10 % | cosine / 5-10 % | cosine / 10 % | cosine / 5-10 % |
| Epochs | 1-3 | 1-2 | 1 | 1 | 1-2 |
| Optimizer | AdamW 8-bit | fused AdamW | AdamW 8-bit | AdamW 8-bit | AdamW 8-bit |
| Weight decay | 0.01 | 0.01-0.1 | 0.01 | 0.01 | 0.01 |
| Max grad norm | 1.0 | 1.0 | 1.0 | 1.0 | 0.1-0.5 |

## Memory
- Each trained parameter costs 2 bytes for the weight, 2 bytes for the gradient and the optimizer state (2 bytes in 8-bit, 8 bytes in 32-bit), plus activations.
- Indicative peaks at 2,048 tokens, QLoRA vs full:

| Model | QLoRA | Full |
|---|---|---|
| ~4B | ~9 GB | ~42 GB |
| ~12B | ~11 GB | ~80 GB |
| ~31B | ~22 GB | ~200 GB |

## Data
- LoRA SFT typically needs only 500-5,000 examples; full SFT benefits from about 10,000.
- Mix in 5-15 % general conversational replay to avoid regressing on other tasks.
- Boilerplate repeated in every example, such as "According to the provided document…", gets reproduced even when no document is given.
- Hold out 5-10 % for validation. Keep the checkpoint with the lowest validation loss, which rises once memorisation starts.
- Small models start with a higher loss than big ones. If it falls steadily, don't stop the run or raise the learning rate.
- On text-only runs, exclude the vision and audio towers from the LoRA instead of deleting them.

## Formatting
- Mask prompt tokens. Unmasked, long prompts can make up more than 90 % of the loss.
- Training only on direct answers makes the model gradually stop using its thinking channel. To keep it, include reasoning traces in at least 50 % of examples. One way to get them: generate traces with a larger model and keep only the ones whose final answer matches the label.
- Multi-turn: drop earlier turns' reasoning from the history.
- Tool calling: the call, the tool response and the final answer form one model turn. Mask the tool response.
- At evaluation, stop on the end-of-turn token as well as on EOS.
