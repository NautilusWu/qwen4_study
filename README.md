# Running Qwen4 locally on one DGX Spark

Studies of the Qwen4 models on one NVIDIA DGX Spark (GB10, 128 GB unified memory), single user. Each part asks one question, locks its tests before running them (sha256), and publishes per-task results, code and a way to recompute every number. The main measure is **minutes per correct answer**: all time, wrong answers included, divided by the number of correct answers.

The earlier series on Qwen3.8 is at https://github.com/NautilusWu/qwen3.8_study.

| Part | Question | Main finding |
|---|---|---|
| [1](qwen4-spark-fp8-engines/) | Qwen4-35B-A3B FP8: vLLM or SGLang, and is the faster one also faster per correct answer? | SGLang with the DFlash2 drafter generates 1.6 times faster per request (72 against 45 tok/s). On the 100 hard problems of VRB-100, 4 requests at a time, the two tie: 47/100 and 44/100 correct, 54 and 51 minutes per correct answer, no difference by the locked rules. |
| [2](qwen4-spark-vs-qwen38/) | Does Qwen4-35B-A3B beat the Qwen3.8 series' setups on the same problems? | Not on these problems. Under Part 1's conditions, Qwen3.8-27B got 57/100 in 37 minutes per correct answer, Qwen3.8-Flash-Next at low thinking 38/100; no accuracy difference passes the locked test. Most misses of all four setups ran out of tokens. |
| [3](qwen4-spark-official-baseline/) | What does each model do when run as its makers ship it: official checkpoint and recipe, highest thinking level, no output cap? | Inkling 2 Mini 72/100, Qwen3.8-27B (BF16) 71/100, Qwen4-35B-A3B (FP8) 62/100; no accuracy difference confirmed. The two mixture-of-experts models finished the set in 9.4-9.8 hours (8.2 and 9.1 minutes per correct answer), the dense 27B in 49.8 hours (42.1). Qwen3.8-Flash-Next never started: a memory spike during model loading ([why](qwen4-spark-official-baseline/FLASH_NEXT.md)). |

## Recommended settings so far

- **Hard reasoning without tools, as fast as possible per correct answer:** with official setups and no output cap, Inkling 2 Mini (its release on vLLM nightly, DSpark drafter, effort 0.99) and Qwen4-35B-A3B FP8 (vLLM nightly, MTP 3, `xhigh`) finish about five times faster than Qwen3.8-27B in BF16, with no confirmed accuracy difference (Part 3). Commands in [Part 3 REPRODUCE.md](qwen4-spark-official-baseline/REPRODUCE.md).
- **Hard reasoning with a 65,536-token cap:** Qwen3.8-27B NVFP4 with its DFlash2 drafter on TensorFold 0.6.0, default thinking, had the most correct answers (Part 2; its lead over Qwen4 is not confirmed). Command in [Part 2 REPRODUCE.md](qwen4-spark-vs-qwen38/REPRODUCE.md).
- **Qwen4-35B-A3B FP8, one user, short tasks:** SGLang (day-0 image) with the DFlash2 drafter. Command in [Part 1 REPRODUCE.md](qwen4-spark-fp8-engines/REPRODUCE.md).
- **Several long requests at once on a hybrid model like Qwen4:** size the number of clients from the KV cache of the start you actually run, and allow a fixed share per request (about 2.4% of the cache each for Qwen4 FP8 on vLLM). Otherwise requests queue and are recomputed (Part 3).
- The engines are a vLLM nightly (Part 3) and day-0 images (Part 1); a recheck on mainline releases is planned.

## License

Code: MIT (each part's `LICENSE`). Task files keep their own licences, stated next to them.
