# Lessons learned: what went wrong and the fix

These come from three versions of [BasicFinQwen](https://huggingface.co/Z3NN001/BasicFinQwen-v0.3-Multilingual), a 4B finance assistant.

## Data

| What happened | Why | Fix |
|---|---|---|
| The memorised answer only appeared when the question matched a training phrasing (10 of 68 real questions) | Only 7 phrasings per item: no compound questions, no names in parentheses | About 17 phrasings per item and language → 100 of 145 |
| Our own test said "great" while real use said "bad" | The test reused training-like phrasings | A private exam of real user questions, never trained on |
| Asked in English, it answered in Spanish | All training data was Spanish | The same answers in every language |
| "Answer in English" was ignored after a Spanish chat | Every training example was single-turn | Two-turn "now in X" and "answer in Y" examples |
| The model drifted toward one language | One big block (documents + answers) existed in a single language only | Balance languages in every block, or shrink that block |
| A crypto refusal appeared on a tax question | 354 near-identical fixed refusals | Vary fixed replies |
| "Max 20 words" or "3 bullets" was ignored | Memorised cards dominate | Add card + requested-format examples |
| An automatic checker flagged 83 % of the data | Noisy checker, validated on a single bad example | Validate checkers on known good and bad samples before trusting them |
| A "verified" card described the wrong concept | The source page redirected elsewhere, and the judge can't see that | Check sources, not only answers |
| A "verified" card had wrong arithmetic | The judge doesn't redo the maths | Review every card that contains numbers |
| Translations kept source-language words | No fixed name glossary | Fixed glossary per language, plus a search pass for leftovers |
| Templated questions had wrong articles and plurals and wrong capitalisation | Mechanical templates | Generate article forms per concept and language once, then review |
| Pasted dashboards: it read the numbers well but invented which company a ticker was | No "unknown entity" examples | Add "I don't know which company that is" examples |

## Cloud GPU

| What happened | Fix |
|---|---|
| An evaluation chain died with SSH, and the stopped-but-billing machine ran 9 h for nothing | An auto-stop on the machine (API, deadline, `trap EXIT`), a guard with its own deadline on your computer, and a human-readable watcher |
| `pgrep -f` over SSH matched itself: false "alive", or the session killed itself | Check by PID file or process name, never by a pattern that appears in your own command |
| Killing the main script with `-9` skipped its `trap` | Keep an independent deadline watcher alive |
| The trainer upgraded torch to a newer CUDA, so fast kernels failed to compile and the GPU sat at 30-40 % | Use a base image with a matching CUDA, or prebuilt wheels |
| An audio package clashed with the new torch and blocked a kernel import | Uninstall the unused package |
| The loss was not visible in the logs | Read `log_history` from `trainer_state.json` in each checkpoint |
| The download reported "failed" though every file had arrived (the archiver returned an error at the end) | Verify per-file checksums before retrying or destroying anything |

## Export and use

| What happened | Fix |
|---|---|
| `<|im_end|>` was printed at the end of every answer | Put the end-of-turn token ID into `eos_token_id` in `config.json` and `generation_config.json` |
| Verified numbers came out wrong (8.38 % instead of 8.52 %) and odd synonyms appeared | Temperature 0 and repetition penalty 1.0 instead of the app's global defaults (1.0 / 1.15) |
| In long chats everything turned into a card, with invented content | Ask separate questions in fresh conversations |
| LaTeX formulas rendered broken in the chat app | Write training answers in plain text (LaTeX fell from 81 to 7 answers of 145) |
