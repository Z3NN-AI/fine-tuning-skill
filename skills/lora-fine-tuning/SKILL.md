---
name: lora-fine-tuning
description: Field-tested practices for LoRA supervised fine-tuning (SFT) of a small model (3-9B) that must reproduce verified answers reliably, in one or several languages, on a rented cloud GPU. It combines Google's published fine-tuning guidance with what worked, and what failed, while building BasicFinQwen. Use it when planning, building data for, launching, monitoring, evaluating or exporting a LoRA/SFT run, or when reviewing hyperparameters, synthetic datasets, catastrophic forgetting or the cost safety of a cloud GPU run. Triggers: fine-tuning, LoRA, QLoRA, SFT, Unsloth, TRL, synthetic dataset, multilingual fine-tune, catastrophic forgetting, vast.ai, RunPod, model card, MLX conversion.
---

# LoRA fine-tuning: practices that worked and mistakes to avoid

These practices come from building **[BasicFinQwen v0.3 Multilingual](https://huggingface.co/Z3NN001/BasicFinQwen-v0.3-Multilingual)**. It is Qwen3.5-4B fine-tuned so that it gives the same verified answer card for 207 finance concepts in 5 languages, however the question is worded. Training took 3 h 20 min on one A100 40 GB and cost under 3 USD.

The Google numbers are summarised in `references/google-recommendations.md`, and every mistake with its fix is in `references/lessons-learned.md`.

## 1. Decide whether you need fine-tuning at all

| Goal | Tool |
|---|---|
| Facts that change, recent information | **RAG**: weights untouched |
| A new language or a large raw corpus | Continued pre-training, mixed with about 10 % replay |
| A format, persona or skill, or **fixed answers the model must reproduce** | **LoRA SFT on one GPU** |
| A large model's reasoning in a small one | SFT on reasoning traces the large model generated |
| Strict correctness (code, math, SQL) | RL with verifiable rewards |

You rarely need every stage. Start from the instruction-tuned (`-it` / chat) checkpoint.

## 2. Hyperparameters

The values below are a good starting point. They match Google's LoRA SFT ranges and worked for us.

| Setting | Recommended | Notes |
|---|---|---|
| LoRA | rank 16, alpha 32, dropout 0, on all attention and MLP projections | About 0.5-2 % trainable. For multimodal bases, keep vision and audio towers out of the LoRA. Check the number of LoRA layers that were actually loaded. |
| Precision | bf16 LoRA | Some newer architectures (e.g. Qwen3.5) are not recommended for QLoRA |
| Learning rate | 1e-4 to 2e-4 | Full fine-tuning needs about 10× lower (1e-5) |
| Effective batch | 16-32 | e.g. 1 × 16 gradient accumulation |
| Schedule | cosine, **3-5 % warmup** | |
| Epochs | 1-3 | |
| Optimizer | AdamW 8-bit, weight decay 0.01, max grad norm 1.0 | |
| Loss | **assistant tokens only** (mask the prompt) | Without masking, long prompts can dominate the loss |
| Checkpoints | 4 or more, evenly spaced | Pick one with a held-out exam, not with the loss alone |

## 3. Data: where most of the result comes from

1. **Verify the answers before you train.**
   - Give every target answer a public source, a writer pass and a judge pass, plus a human (or strong-model) review of anything flagged or containing numbers.
   - An LLM judge cannot spot a **wrong source**: a redirect can make a correct-looking card describe the wrong concept.
2. **Phrase the same question many ways, always with the exact same answer.**
   - Bare question, with article, with the English name in parentheses.
   - Compound questions ("X and how to interpret it"), "how is it calculated", "how is it used".
   - Typos, slang, and "briefly" mapped to a short version.
   - With 7 phrasings per concept the model only answered with its card when the question matched a training phrasing: 10 of 68 real questions. With about 17 phrasings it did so in 100 of 145. About 30 views per answer (phrasings × epochs) was enough to fix it.
3. **Multilingual:**
   - Put each answer in every language, using a fixed glossary of concept names per language.
   - Add "question in X, answer in Y" examples.
   - Add two-turn "now in German" examples and examples that follow a user who switches language.
   - A model trained single-turn will not switch language mid-chat.
4. **Several questions in one message:** short answers for 3-4 questions, long ones for 2.
5. **"I don't know"** for made-up but plausible names. Also test **real** concepts that have no card, to check the model doesn't refuse everything.
6. **Replay of general chat**, 5-15 % or a bit more, **answered by the base model itself** (self-distillation). This limits forgetting and invention.
7. **Vary every fixed reply.** Hundreds of identical refusals ("I don't cover crypto…") make that reply fire on unrelated questions. Google warns the same about boilerplate such as "According to the provided document…".
8. **Balance languages within every block.** A single block that answers in only one language pulls the whole model toward it.
9. **Keep a private exam that is never trained on.** Check it is excluded when building the mix, by comparing normalised text. An exam built from training-like phrasings overestimates the model.

## 4. Running on a rented GPU without losing money

- **Every run gets an automatic stop from minute one**, in two places:
  - **On the machine:** a hard deadline that stops the instance through the provider's API, plus a `trap EXIT` that stops it when the script ends.
  - **On your computer:** a guard with its own deadline. It downloads the results with checksums, then stops the instance. Stopping is not destroying: destroy only after you have verified the download.
- **A watcher the human can read**, refreshed every minute and raising a sound notification on **any** anomaly:
  - the instance is down, the guard is dead, or SSH keeps failing;
  - the ETA is past the deadline;
  - the log has been silent for more than 10 min;
  - the loss is NaN, exploding or near zero, or the eval loss is rising;
  - any error or warning line appears.
- Don't use `pgrep -f "<pattern>"` over SSH: it matches its own command line, so it gives a false "alive" or kills your own session.
- Some trainer versions don't print the loss to stdout. Read it from `checkpoint-*/trainer_state.json`.
- **Pick the machine by network speed, not only by GPU.** Billing starts the moment you rent, and a lot of the run is spent moving data, not training:

  | What gets moved | Typical size (4B model) |
  |---|---|
  | Python packages: torch, trainer, vLLM | 5-10 GB |
  | Base model download | ~9 GB in bf16 |
  | Your dataset upload | tens of MB to several GB |
  | Checkpoints and results download | 0.5-10 GB (much more if you keep merged models) |

  - **Rule of thumb:** minutes ≈ GB × 8,000 / Mbps / 60. For 20 GB that is ~27 min at 100 Mbps, but under 3 min at 1,000 Mbps. On a slow host you can pay a whole hour of GPU just to wait for downloads.
  - **On the offer, check:**
    - download and upload speed (e.g. `inet_down` / `inet_up` on vast.ai): prefer hundreds of Mbps or more;
    - **bandwidth price per GB/TB**: some hosts charge for traffic, and that adds up when you move tens of GB;
    - disk large enough for packages, base model, checkpoints and merged copies.
  - **Your own connection matters too.** Upload only what the server can't fetch itself. Let the server download the base model and packages directly, and send only your dataset and scripts.
  - Start the slow installs (e.g. the evaluation environment) in the background while training runs.
- A 40 GB A100 is plenty for a 4B LoRA; an H100 is not needed.
- Match the image's CUDA to the version the trainer installs. Otherwise fast kernels fail to build and the GPU sits at 30-40 %.
- Run a full training, not a reduced one to save a few cents. A smaller run gives results you can't trust.

## 5. Evaluation

- Evaluate a **merged copy of each checkpoint** with vLLM, greedy. Generating with the training stack can take hours per checkpoint.
- Include these test types:
  - Unseen phrasings of known items, scored as exact match, similarity ≥ 0.90 and < 0.50, with the response language checked.
  - Language requests.
  - Made-up names, which must refuse.
  - Real items with no card, which must **not** refuse.
  - Format controls: "max 20 words", "3 bullets".
  - A guardrail question.
  - Off-topic questions, to check the model doesn't answer them in the card format.
  - The private exam, one fresh conversation per question.
- Language detectors confuse close languages (Spanish and Portuguese). Before blaming the model, compare against the expected answer.
- Read real answers yourself and try real use cases, such as pasted dashboards and dictated questions in another language. Automatic scores miss invented facts.

## 6. Export and use

- Merge the LoRA into the base in bf16, then quantise: for example MLX 8-bit, group 64, for Apple silicon.
- **Check the end-of-turn token.** If the chat template's end token (e.g. `<|im_end|>`) is missing from `eos_token_id`, it gets printed in the output instead of stopping generation.
- Serve memorised answers with **temperature 0, repetition penalty 1.0, and thinking off** if you trained without thinking. Sampling and repetition penalties make the model paraphrase verified text and garble numbers.
- Ask questions in fresh conversations. In very long chats full of cards, the model starts formatting everything as a card and invents content.
- Model card: results, known limitations, recommended settings, and how the data was made (e.g. "private synthetic dataset").

## 7. Known trade-offs to plan for

- **Training only on direct answers erodes the thinking mode.** Google suggests at least 50 % of examples with reasoning traces if you want to keep it.
- **Memorised cards can override format instructions.** Add examples where the card is given in a requested format ("in 20 words", "in 3 bullets").
- **Unknown entities.** The model may invent what an unknown ticker or name is. Add "I don't know which company that is" examples.
- **Cover edge cases in the answers themselves**, for example what a negative ratio means.
