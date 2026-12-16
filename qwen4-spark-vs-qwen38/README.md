# Part 2: On 100 hard problems, the older Qwen3.8-27B answered 57 against 47 and 44 for Qwen4-35B-A3B, and faster per correct answer, but the lead does not pass the locked test

[Part 1](../qwen4-spark-fp8-engines/) ran the new Qwen4-35B-A3B (FP8) on one DGX Spark (GB10, 128 GB unified memory) with vLLM and with SGLang, and scored both on the 100 problems of VRB-100. This part asks whether the new model beats the previous series' setups on the same machine. It runs Qwen3.8-27B and Qwen3.8-Flash-Next under **exactly Part 1's conditions** (same problems, prompts, seeds, sampling, token cap, time limit, 4 requests at a time) and compares them problem by problem with Part 1's two Qwen4 rows.

The tests were locked before the run (sha256, [PREREGISTRATION.md](PREREGISTRATION.md)). The main measure is **correct answers**; **minutes per correct answer** (all time, wrong answers included, divided by the number of correct answers) is reported as a reference, because the Qwen4 rows were measured in an earlier session on other engines.

## Results

**VRB-100, 4 requests at a time, the model cards' sampling, 65,536-token cap** (Qwen3.8 rows 2026-12-07/08; Qwen4 rows from Part 1, 2026-12-06/07):

| Model and setup | Correct | Answered wrong | No valid answer | Hours of item time | Minutes per correct answer |
|---|---|---|---|---|---|
| **Qwen3.8-27B** NVFP4 + DFlash2, TensorFold 0.6.0, default thinking | **57/100** | 14 | 29 | 35.04 | **36.9** |
| Qwen3.8-Flash-Next NVFP4 + MTP, TensorFold 0.6.0, low thinking | 38/100 | 18 | 44 | 29.70 | 46.9 |
| Qwen4-35B-A3B FP8, vLLM + MTP 1 (Part 1) | 47/100 | 16 | 37 | 42.55 | 54.3 |
| Qwen4-35B-A3B FP8, SGLang + DFlash2 (Part 1) | 44/100 | 12 | 44 | 37.62 | 51.3 |

| Claim (locked before the run) | Result | Verdict |
|---|---|---|
| The two differ in accuracy (exact McNemar test per pair, Holm correction over the four pairs, adjusted p < 0.05) | 27B vs vLLM: 17 problems only the 27B got right, 7 only vLLM, p = 0.064 (Holm 0.19). 27B vs SGLang: 19 against 6, p = 0.015 (Holm 0.059). Flash Next vs vLLM: 8 against 17, p = 0.11 (Holm 0.22). Flash Next vs SGLang: 8 against 14, p = 0.29 (Holm 0.29). | **not confirmed for any pair** |
| Accuracy difference, Qwen3.8 minus Qwen4 (95% paired bootstrap interval; reported either way) | 27B: +10 points (+1 to +20) against vLLM, +13 (+4 to +23) against SGLang. Flash Next: -9 (-19 to 0) and -6 (-15 to +3). | reported |
| Faster per correct answer (ratio >= 1.05 and the 95% interval beyond 1; reference only, different sessions and engines) | 27B / vLLM 0.679 (0.551-0.821); 27B / SGLang 0.719 (0.558-0.897); Flash Next / vLLM 0.863 (0.676-1.127); Flash Next / SGLang 0.914 (0.702-1.206) | **27B faster than both**; Flash Next neither |

For the 27B, the two statistics point different ways: the bootstrap intervals of the difference exclude zero, but the locked test (exact McNemar with Holm over four pairs) does not reach p < 0.05. By the rule written in advance, the 27B's lead is **not confirmed**. With 100 problems, only large differences can pass: with 25 discordant problems, an uncorrected p < 0.05 already needs about 18:7, and the Holm correction raises the bar further.

![Correct answers against minutes per correct answer](figures/accuracy_vs_time.png)

## What this means

- **On hard reasoning without tools, switching from the Qwen3.8 series' best setup to Qwen4-35B-A3B did not bring more correct answers on one Spark.** If anything, the dense 27B is ahead: 10-13 points more and about 30% less time per correct answer. Neither direction is confirmed by the locked test.
- **The time comparison crosses sessions and engines** (TensorFold 0.6.0 against day-0 vLLM and SGLang images, two days apart). The Qwen3.8 series found that the same setup can differ by 14-15% between sessions (its Part 11), so treat the 0.68-0.72 ratios as indicative.
- **Flash Next at low thinking is a poor fit for these problems** (next section). On the Qwen3.8 series' private task sets it was the more accurate of the two Qwen3.8 models; here it got 19 fewer than the 27B (3 problems only Flash Next solved, 22 only the 27B; p = 0.0002, uncorrected, reported only).

## Flash Next: low thinking was the wrong setting here (found after the run, not tested)

- **Why low:** the user chose, for each Qwen3.8 model, its most accurate single-request setting in the Qwen3.8 series. For Flash Next that was low thinking (384/400 against 364/400 at its default on the series' private task set, [Qwen3.8 Part 6](https://github.com/NautilusWu/qwen3.8_study/tree/main/qwen38-spark-flash-next)), where long thinking often ran into loops.
- **It thought too little for VRB.** Its correct answers used a median of about 12,000 output tokens, the 27B's about 23,000. On the 22 problems only the 27B solved, Flash Next answered 11 wrong, 5 without a valid final line, 3 with no reply text and 3 at the cap.
- **25 replies ended with no reply text at all.** The request finished normally (finish reason `stop`) after 38,579-65,347 reasoning tokens (median 55,924), and nothing was written after the thinking. The 27B had no such reply. These were mostly very hard problems: the 27B solved only 3 of the 25. Raw tokens were not logged, so we cannot tell whether the model stopped inside its thinking or closed it and stopped at once.
- 8 more replies had text but no valid answer line (3 ended with a `FINAL:` line in the wrong form, 5 had none).
- Flash Next at its default (highest) thinking level was not run on VRB-100.

![How the replies ended](figures/outcomes.png)

## Most misses ran out of tokens (found after the run, not tested)

- **No row solved 32 of the 100 problems. On 24 of them all four rows ran out of room** (still reasoning at the 65,536-token cap, or Flash Next's empty stop). On only 2 did all four give a wrong answer.
- **The long end still pays off.** The 27B's correct answers by output length: 23 under 16K tokens, 16 at 16-32K, 10 at 32-48K, 8 at 48-65.5K (Qwen4 on vLLM: 20, 13, 7, 7). Both Qwen3.8 models support 262,144 tokens of context; a larger cap was not tested.
- **Capped replies were not stuck in loops.** The Qwen3.8 series' loop detector (its Part 7) fired on 0 of the 27B's 29 capped replies and 1 of Flash Next's 11. Their last 8,000 characters compress like ordinary text (zlib ratio 0.22-0.44 and 0.17-0.42).

## Other findings (reported only, not tested)

- **Sampling against greedy for the 27B:** 57/100 here against 56/100 in Part 1's greedy reference run (10 problems only this run solved, 9 only the greedy run).
- **The rows solve different problems.** At least one Qwen3.8 row solved 60/100, at least one Qwen4 row 53/100, any of the four 68/100. 15 problems were solved only by a Qwen3.8 row, 8 only by a Qwen4 row.
- **By category:**

  | Category (20 problems each) | 27B | Flash Next | Qwen4 vLLM | Qwen4 SGLang |
  |---|---|---|---|---|
  | math | 8 | 8 | 5 | 7 |
  | logic | 10 | 5 | 11 | 9 |
  | algorithms | 12 | 8 | 11 | 9 |
  | novel rules | **8** | 1 | 2 | 1 |
  | error and sufficiency | 19 | 16 | 18 | 18 |

  Most of the 27B's lead comes from "novel rules". One run, 20 problems per category: a description, not a finding.
- **Public against private problems:** 27B 24/40 and 33/60; Flash Next 16/40 and 22/60; vLLM 16/40 and 31/60; SGLang 19/40 and 25/60. The public problems may be in training data.
- **Speed and energy:** per-request generation speed with 4 requests at once, 30.6 tok/s (27B) and 31.6 (Flash Next), against 25.7 and 32.7 for Qwen4 on vLLM and SGLang. The 27B drew about 68 W against 33 W for Flash Next, so energy per correct answer was 39.2 kJ (27B), 24.3 (Flash Next), 26.1 and 23.6 (Qwen4).
- **Memory available after loading:** 27B about 92 GiB (lowest during the run 79 GiB), Flash Next about 37.6 GiB (lowest 27.9 GiB).

## Conditions

- **Machine:** one DGX Spark (GB10), kernel 7.0.0-1019-nvidia, driver 580.178.04, single user. Display off: no active monitor in any of 1,020 checks. No other model server on the GPU.
- **Engine:** TensorFold 0.6.0, image `qwen38-tensorfold-repro:0.6.0-trace` (`sha256:75d748c5ad605502eaa632ba1e7d82f42292deda13b0b77c575a62ee3ee1b93a`), as in Parts 4-14 of the Qwen3.8 series.
- **Qwen3.8-27B** (dense): `nvidia/Qwen3.8-27B-NVFP4` @`482ca0f3832238542f8f5295dde86b5f22711d80` with the drafter `z-lab/Qwen3.8-27B-DFlash2` @`50307d4c4cde6860d4eee73e2547cd786fe8e8a4`; context 163,840; 4 parallel streams; default thinking (the chat template's default, `xhigh`). The same server config as the 4-request reference row of Part 1's speed test.
- **Qwen3.8-Flash-Next** (mixture of experts, 512 experts, 10 per token): `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` @`7c4f1bc1a2d6847e0cbc01ac6b823f00251de8dd`, its own MTP head (confidence 0.6, up to 6 drafts), BF16 KV cache; context 81,920; 4 parallel streams; `reasoning_effort` low. Server flags as in Qwen3.8 Part 6 except port, container name, context and parallel streams.
- **Qwen4-35B-A3B** (mixture of experts, 3B active): Part 1's E3 rows, not rerun ([Part 1 conditions](../qwen4-spark-fp8-engines/README.md#conditions)).
- **Sampling:** temperature 1.0, top_p 0.95, top_k 20 for all four rows (the `generation_config.json` of both Qwen3.8 checkpoints holds the same values as Qwen4's model card). The same seed per problem as Part 1.
- **VRB-100 protocol (Part 1's E3):** VRB's system prompt and strict scoring (one final line `FINAL: <JSON>`, compared exactly); cap 65,536 tokens; 90 minutes per problem (never reached; the longest took 58 minutes); 4 requests at a time, each problem once. Blocks in ABBA order (27B, Flash Next, Flash Next, 27B; 50 problems each, a fresh server per block), 17 hours in one session.
- **A workaround for Flash Next with several streams.** TensorFold 0.6.0 fails every running request when a prompt of 245-248 tokens lands on a stream slot that has not grown yet ([Qwen3.8 Part 12](https://github.com/NautilusWu/qwen3.8_study/tree/main/qwen38-spark-four-streams#flash-next-at-2-and-8-streams-not-run)); three VRB problems have prompts of exactly that length. Before the problems, each Flash Next block therefore sent 4 public long prompts at once (16 output tokens each), which grows all 4 slots, and then a wave of public filler prompts of 246, 247, 248 and 247 tokens that had to succeed. Both waves succeeded and no request failed in either block. A check before the run could not make the failure happen on fresh slots with 4 streams either, so this shows that nothing failed, not that the warm-up was needed. None of these requests was counted.

## Limitations

- **Times are not comparable across the rows' sessions:** the Qwen4 rows ran two days earlier on other engines. Accuracy is the main result.
- **Whole setups, not models at equal precision:** the Qwen3.8 models run NVFP4 weights, Qwen4 FP8.
- **Thinking levels differ by design:** each model at the setting chosen in advance (27B default, Flash Next low, Qwen4 high). Flash Next at its default and Qwen4 at `xhigh` were not run.
- **One sampled run, 100 problems:** intervals are wide and only large differences can be confirmed.
- **The 65,536-token cap cut off 29 (27B), 11 (Flash Next), 37 and 43 (Qwen4) replies.** Scores at a larger cap could differ, and could change the ranking.
- **Flash Next's setup differs from Qwen3.8 Part 6** in two ways: sampling instead of greedy decoding, and 4 streams instead of 1.
- **Flash Next's empty replies are not explained.** The raw tokens were not logged.
- **VRB's 40 public problems may be in training data.** Public and private scores were similar for all four rows.

## The task set

VRB-100 v1.0.0, as in Part 1: the author's own set of 100 verifiable reasoning problems in five categories (math, logic, algorithms, novel rules, error and sufficiency). The 40 public problems are in [Part 1's folder](../qwen4-spark-fp8-engines/tasks/vrb100_public/), with their licences. The 60 private problems (dev 20, holdout 40) were never sent to any cloud model; this repository has only their ids and per-problem results, no text, no model output and no hash of either.

## Files

| Path | Content |
|---|---|
| [PREREGISTRATION.md](PREREGISTRATION.md) | the locked plan: hashes, rules, results, deviations, the pre-run check of the Flash Next workaround |
| [REPRODUCE.md](REPRODUCE.md) | recompute every number without a GPU; start both Qwen3.8 setups; rerun the 40 public problems |
| [data/p2_items.csv](data/p2_items.csv) | every problem for the 27B and Flash Next by VRB id: result, tokens, times, finish reason, loop flag and zlib ratio for capped replies, two answer-format flags |
| [data/p2_blocks.csv](data/p2_blocks.csv), [data/p2_run.json](data/p2_run.json) | the four blocks (start-up, memory, power, probe waves, display checks) and the problem order |
| [data/precheck_flash_next.json](data/precheck_flash_next.json) | the pre-run check of the Flash Next workaround |
| [data/tests_preregistered.json](data/tests_preregistered.json), [data/reported_only.json](data/reported_only.json) | the locked tests; every other number in this README |
| [code/](code/) | the runner, the pre-run check and the locked analysis as run ([differences](code/AS_RUN_DIFFERENCES.md): local paths only), both server configs; written for this repository: `tables.py`, `run_vrb_public_p2.py` |
| [figures/](figures/) | the two figures and the script that draws them |
| [scripts/recheck.sh](scripts/recheck.sh) | recompute every table and test and compare with `data/` |

The Qwen4 rows, the 27B greedy reference and the 40 public problems come from Part 1's folder next to this one; `code/tables.py` reads them from there.

Code: MIT ([LICENSE](LICENSE)).

**Next:** [Part 3](../qwen4-spark-official-baseline/) runs each model as its makers ship it (official checkpoint and serving recipe, highest thinking level, no output cap) on VRB-100: Inkling 2 Mini, Qwen3.8-27B and Qwen4-35B-A3B, and explains why Qwen3.8-Flash-Next never started.
