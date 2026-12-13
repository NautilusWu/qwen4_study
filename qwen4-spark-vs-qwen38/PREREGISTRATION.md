# Pre-registration

Part 2 has one question and one locked plan (P2-E1). This file is an English summary of the Chinese original; the hashes are of the original files as locked.

How the lock worked:
- Before the run, the plan and every file the run used (code, both configs, Part 1's runner, harness and analysis, the loop detector, VRB's scorer, protocol and all task files, the warm-up prompts, and Part 1's E3 results used for the comparison) were listed with their sha256 in a lock file, and the plan was copied as `PLAN.locked.md`.
- The run script checked the lock at the start and at the end. Both checks passed.
- Results were appended to the plan only after the run, below the locked text; a check confirmed that the plan still begins with its locked copy (`verify-prefix`). The locked text was never edited.

| Plan | Locked (2026) | Lock file sha256 | Locked plan sha256 | Files |
|---|---|---|---|---|
| P2-E1: Qwen3.8-27B and Qwen3.8-Flash-Next on VRB-100, against Part 1's Qwen4 rows | 12-07 19:34 | `c963c4b4f1f69f7248fec819531ea7ea367dd489a4c22ea060cf07c3f22823ae` | `29043acc217ad00206089568f598c38b85728f49d8a6e18457e13fa6eb6b7672` | 53 |

VRB-100's public questions and keys in the lock have the sha256 listed in Part 1's [tasks/vrb100_public/LICENSES.md](../qwen4-spark-fp8-engines/tasks/vrb100_public/LICENSES.md). The lock also covered VRB's private questions and keys, its scorer and protocol.

## The question

Under the same conditions as Part 1's E3, do Qwen3.8-27B and Qwen3.8-Flash-Next answer more or fewer VRB-100 problems than Qwen4-35B-A3B, by how much (with intervals), and how does time per correct answer compare?

## User decisions before locking (2026-12-07)

- Run the two Qwen3.8 models on VRB-100 "to see how big the gap really is".
- The 27B is rerun with sampling; its earlier greedy run (56/100, Part 1's reference) is reported only.
- Flash Next's multi-stream failure on TensorFold 0.6.0 is handled by growing all 4 stream slots before the problems (the option recommended to the user; see below).
- Thinking: each model at its most accurate single-request setting in the Qwen3.8 series; the levels need not match. Flash Next low (384/400 against 364/400 at its default), 27B default (372/400 against 363/400 at low), on the series' private 400-task set with greedy decoding. Voting methods are out of scope.
- The results become Part 2 of the Qwen4 series.

## Design

- **Rows:** 27B (`configs/q27_tf060_p4.json`, byte-identical to the reference config used in Part 1) and Flash Next (`configs/fn_tf060_p4_low.json`: Qwen3.8 Part 6's flags, 4 streams, context 81,920, `reasoning_effort` low). Qwen4's two rows are Part 1's E3 results, not rerun.
- **Fixed as in E3:** all 100 problems; VRB's system prompt plus the problem, no extra line; order by seed 7919, problems 1-50 group 1, 51-100 group 2 (E3's own `load_rows`); temperature 1.0, top_p 0.95, top_k 20; seed per problem `seed_for(id, 1)`; cap 65,536 tokens; 5,400 s per problem; 4 clients, closed (each problem once); a fresh server per block; warm-up W01 and T01 at 8,192 tokens, not counted.
- **Blocks (ABBA):** 27B group 1, Flash Next group 1, Flash Next group 2, 27B group 2.
- **Flash Next prewarm and probe** (every Flash Next block, after the server is ready, before E3's warm-up; greedy requests, not counted):
  1. *prewarm:* Part 1's 4 public 8K long-context prompts at once, 16 tokens each, so that each of the 4 slots is admitted with a prompt over 256 tokens and grows to 8,192 rows;
  2. *probe-cal:* two public filler prompts one after the other, to calibrate prompt length (asserted: 10 more filler words = 20 more tokens);
  3. *probe-wave:* 4 public filler prompts of 246, 247, 248 and 247 tokens at once. Every request must succeed, else the block stops before the problems and nothing is retried.

  Written in advance: the wave did not fail on fresh slots in the pre-run check either, so it can only show that nothing failed before the problems; the prewarm rests on reading the engine code (grown slots are 8,192 rows and shrink back only under memory pressure, after an error, or at server warm-up).

## Tests (locked)

- **Scoring:** VRB's scorer, strict (one final line `FINAL: <JSON>`, exact). Invalid, missing and timed-out count as wrong.
- **Four pairs:** 27B against vLLM, 27B against SGLang, Flash Next against vLLM, Flash Next against SGLang (vLLM and SGLang = Part 1's E3 rows).
- **Accuracy:** exact two-sided McNemar test per pair; Holm correction over the four p values. **"The two differ":** Holm-adjusted p < 0.05. The difference (Qwen3.8 minus Qwen4) and its 95% interval are reported either way: 10,000 paired bootstrap resamples of problems, seed 2026, a fresh generator per pair, problems in sorted id order (E3's procedure).
- **Time per correct answer:** the sum of the 100 per-problem times / correct answers (E3's definition). Ratio Qwen3.8 / Qwen4 with an interval from the same resamples, judged by E3's rule (slower / faster >= 1.05 and the interval beyond 1). **Reference only:** the rows ran in different sessions on different engines; conclusions rest on accuracy.
- **Power, written in advance:** with 100 problems only large differences are detectable (with 20 discordant problems, 15:5 is needed for p < 0.05; the Holm correction raises the bar further).

**Stop rules (E3's, plus one):** a server that does not start: wait for a free GPU, retry once, then stop. A server or connection error, the memory guard, or a dead container: stop after that block. A failed request in the Flash Next probe: the block sends no problems. A problem over the time limit counts as wrong. Nothing is rerun with changed settings. None of these fired.

**Report only:** Flash Next against the 27B; 27B sampled against 27B greedy; vLLM against SGLang (already in Part 1); which problems each generation solved; correct answers by split, category and design difficulty; how the replies ended; the loop detector and zlib ratio on capped replies; tokens, time, energy and per-stream speed; per-block start-up, memory, probe results and display state.

## Pre-run checks (before locking)

- **Fake server, whole run** (no GPU): 4 blocks of 50; every problem sent once per model with E3's seed, cap and order; both Flash Next blocks did the prewarm and probe; scoring and summary ran. The summary recomputed E3's two rows as 47/100 and 44/100 with McNemar p = 0.6072, as in Part 1. Holm was checked with constructed p values.
- **Flash Next on the real server, try 1** (sampled requests): the server started in 148 s with 37.0 GiB available. My calibration was wrong (probe numbers of different token lengths, so the length assertion failed) and the later steps did not run. Before that, a wave of 247, 248, 249 and 248 tokens on fresh slots had all succeeded.
- **Try 2** (greedy probes, two-digit numbers): start 71 s, 37.9 GiB available. **Negative control:** a wave of 246, 247, 248 and 247 tokens on fresh slots, lengths exactly on target, **all 4 succeeded: the failure did not occur.** The earlier reproduction (Qwen3.8 series, 2026-11-19/20) used 8 streams and 8 prompts at once, which need two prefill passes; 4 streams fit in one, which may lack the timing needed. The cause was not found. Then the locked hook: prewarm 0 errors, calibration difference 20, wave all succeeded with exact lengths. Then E3's warm-up and two short public problems at low thinking, sampled, cap 8,192, at once: VRB-P013 and VRB-P009 both correct, both ending with a `FINAL:` line. ([data/precheck_flash_next.json](data/precheck_flash_next.json))

## Results (appended to the plan after the run)

- **Run:** 2026-12-07 19:35 to 12-08 12:37. Lock checks passed at start and end. 4 blocks of 50 problems, 0 server errors, 0 time-outs, memory guard silent. Both Flash Next probe waves were 246, 247, 248 and 247 tokens and all succeeded; no multi-stream failure occurred in either block. Cap hits: 27B 29, Flash Next 11.
- **Main tests:** 27B 57/100, Flash Next 38/100, against 47/100 and 44/100. Pairs (only Qwen3.8 right : only Qwen4 right, McNemar p, Holm p): 27B-vLLM 17:7, 0.0639, 0.1917; 27B-SGLang 19:6, 0.0146, 0.0585; Flash Next-vLLM 8:17, 0.1078, 0.2155; Flash Next-SGLang 8:14, 0.2863, 0.2863. **Accuracy: not confirmed for any pair.** The 27B's bootstrap intervals exclude zero (+1 to +20 and +4 to +23 points) while the locked test does not pass; both are reported.
- **Time per correct answer (reference only):** by E3's rule the 27B is faster than both Qwen4 rows (0.679 and 0.719); Flash Next is faster than neither.
- **After the run, not in the plan (description only):** of Flash Next's 44 invalid replies, 11 hit the cap; 25 ended normally with no reply text after 38,579-65,347 reasoning tokens; 8 had text without a valid answer line (3 ended with a malformed `FINAL:` line, 5 had none). All 29 of the 27B's invalid replies hit the cap. Only lengths and format were counted; the replies were not read.

## Deviations and corrections

- **A passive connection check was added during the run** (not in the plan): from 2026-12-07 22:18, every 5 seconds, a log of any client other than the runner connected to the server port. It missed the first 2 h 43 min of block 1 and logged no other connection until the end.
- **A wrong note, corrected in the plan by a later appended entry:** the first results note said the display state could not be read, because one of the two recorded fields (`xset`'s DPMS state) always reads "On". The other field, the number of active monitors from `xrandr`, was 0 in all 1,020 checks: the display was off for the whole run, as planned.
- **A citation in the plan was wrong:** it attributed the Qwen3.8 series' 14-15% difference between sessions to its Part 13; it is in its Part 11. The README cites Part 11.
