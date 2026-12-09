# Pre-registration

Part 1 has one question (which engine, and is the faster one also faster per correct answer) and six locked plans. This file is an English summary of the Chinese originals; each hash is of the original file as locked.

How the locks worked:
- Before each run, the plan and every file the run used (code, configs, prompts, task files) were listed with their sha256 in a lock file, and the plan was copied as `PLAN.locked.md`.
- The run script checked the lock at the start and at the end. All checks passed.
- Results were appended to the plan only after the run, below the locked text; a check confirmed that the plan still begins with its locked copy (`verify-prefix`). The locked text was never edited.

| Plan | Locked (2026) | Lock file sha256 | Locked plan sha256 | Files |
|---|---|---|---|---|
| E0: harness check on a known setup | 12-04 11:01 | `85d96a7ec0c5008eac4de98ae10e2150b8d5b024608f4897068bf60d30d94e9c` | `bc96567eda5e165a87aae10d385cd1b8f86c15ef9a728628a5d67915eed60e0a` | 17 |
| E0b: harness re-check (concurrency mode) | 12-04 17:33 | `03495e676337b987e7d5145cb5ba3151dea26b4f3ae3554b122caf8cb0860687` | `850290c461e16893a5aa19ce5603c7f10269984dbb142e7f3fe3a395fbc16b2a` | 16 |
| E1-day0: can the day-0 images serve the model | 12-04 22:22 | `d243c6c88e42a194d489ec4dca5ebc0d9b90156099ba95fd46db7e74d374475f` | `50788774e33c699a09e481dc950861cf0e1dd8c89775afa8c89eb9131431c58e` | 37 |
| E1 addendum: greedy repeat control | 12-05 14:12 | `d7eaa530f14dc60046d8c8688f0f0b0316691d96618d5ba98e9cc8d0e970f8fb` | `5b6847c46a87516c3b7432d1cae5e1a3208ccd70bef441522c3456cd6220d0ef` | 26 |
| E2: speed (setting selection + ranking) | 12-05 19:13 | `d1fa462692862fb92a025e4b0e0476d01434050e89155e07bafc0b4146673cba` | `394c10fc1bb03fc6247e0b14d3ae4ce2f440c531e75b8280cd4ced1c3d4517c5` | 47 |
| E3: accuracy and time per correct answer | 12-06 13:20 | `f79be1d43cf527fff2421ef37a95335f5a819ce2eabd358fb0f4fbf368757526` | `9006cfab6bf258078ae4d62699cffe8c36013160877b7fdc8ce12af4df8de1ac` | 28 |

Public input files in the locks: the short speed prompts `prompts/short/prompts.jsonl` (sha256 `40fe4ffdbf79590b7283e26d824bd1206d5e11b22700f69e37cd8167863f38f8`), the long-context prompts `prompts/longctx/longctx.jsonl` (`ccf8a15094c9829ac72fbc2f950a20b0638b22c79681f1e7ed66cc1d6339a1de`), and VRB-100's public questions and keys (hashes in [tasks/vrb100_public/LICENSES.md](tasks/vrb100_public/LICENSES.md)). The E3 lock also covered VRB's private questions and keys, its scorer and protocol.

## E0 and E0b: harness checks (not experiments)

**Why.** Before the Qwen4 engines were usable, run the measuring harness end to end on a known setup (the Qwen3.8 series' Qwen3.8-27B NVFP4 + DFlash2 on TensorFold 0.6.0) and find design problems.

**What.** No-GPU tests of the client against a fake server with a known speed (token timing, multi-token bursts, tool-call assembly, errors, time limits, energy integration, the checks on right and wrong outputs), then the short and long prompts at one and four requests.

**Result.** All checks passed. Kept for E1-E3: the speed formula, the prompt checks, closed-mode concurrency (each prompt once, until the last one ends). Not adopted: a time-window concurrency mode tried in E0b.

## E1-day0: compatibility (recorded only)

**Question.** Can each day-0 image load the FP8 checkpoint on GB10 with its published DGX Spark flags, and is the output sound?

**Items** (MTP on, then a second server with MTP off): load time and memory; Qwen3.8 Part 4's 5 public example tasks (sampled); 10 short prompts with greedy decoding, MTP on against off; 6 tool-call prompts; 4 prompts of 128K tokens. A fallback ladder (lower memory fraction, then eager mode) was written in advance and not needed.

**Result** ([data/e1_compat.json](data/e1_compat.json)): both images started at the first level. Examples 4/5 (vLLM; one C++ task wrong, a model error) and 5/5 (SGLang); tool calls 6/6; 128K 4/4 on both. MTP raised single-request speed 1.35 times (vLLM) and 1.45 times (SGLang). Greedy text with MTP on and off was identical on 0/10 prompts on both engines, with equal checker results.

## E1 addendum: greedy repeat control (locked before it ran)

**Question.** Are the on/off differences caused by MTP, or does greedy decoding differ between runs anyway?

**Design.** Per engine, fresh servers: MTP off twice, then MTP on twice, the same 10 prompts. Rule written in advance: if MTP-off text is not identical to the day-0 MTP-off text on 10/10 prompts, the on/off differences cannot be attributed to MTP.

**Result.** vLLM 9/10, SGLang 2/10: by the rule, neither can be attributed. Reported only: on vLLM, reruns differed rarely and late while MTP on/off differed early at the same positions every time, so MTP does change vLLM's greedy output; on SGLang, greedy output differs even between two passes on one server.

## E2: speed

**User decisions before locking (2026-12-05):** run vLLM and SGLang on the day-0 images (digest-locked, labelled "day-0", recheck when mainline releases ship); quality is judged by E3; TensorFold and TokenSpeed later; add SGLang's DFlash2 drafter to the tuning; display off.

**E2a, setting selection (reported, picks go straight to E2b).** Only knobs that the engines' Qwen4 documents mention for GB10 / DGX Spark:
- vLLM: MTP off, 1-5 drafts; then, for the pick, FlashInfer autotuning on.
- SGLang: NEXTN off, 1-5 steps; DFlash2 (block 8, draft KV BF16, block verification, memory fraction 0.65).

One block per setting: warm-up, the 10 tuning prompts, a 32K prefill probe. Eligible: started, no errors, memory guard silent, >= 8 GiB free after loading, checks >= 6/10 and not 4 or more below the engine's "off" setting. Score: geometric mean of the tuning prompts' generation speeds. Pick the highest; settings within 2% count as tied and the one with the fewest drafted tokens wins. Autotuning is kept only if >= 1.02 times the score, or >= 0.98 times with >= 1.05 times the prefill speed.

**E2b, ranking (locked test).** vLLM's pick, SGLang's pick and the reference, three passes in a Latin-square order, one fresh server per block: warm-up, then the 30 test prompts one at a time (S1), the 12 long-context prompts (S3), and in pass 1 the 30 prompts at 2 and 4 requests at once (S4).
- Generation speed = (completion tokens - 1) / (time of the last token - time of the first).
- Per prompt, the median of the 3 passes; an engine's score is the geometric mean over the prompts.
- **"A is faster than B":** the geometric mean of the per-prompt ratios >= 1.05 and the lower bound of its 95% interval (10,000 paired bootstrap resamples of prompts, seed 2026) > 1.00. The faster of vLLM and SGLang is first, otherwise a tie. The reference row is reported, not ranked.

**Result.** E2a picked vLLM MTP 1 (MTP 2 was 0.7% faster, so tied, and has more drafts; autotuning 0.987 times, not kept) and SGLang DFlash2 (71.9 against 49.1 for the next). E2b: SGLang 72.44, vLLM 44.82, reference 56.89 tok/s; SGLang / vLLM 1.616 (1.457-1.800, 29 prompts): **SGLang first.** One SGLang prompt (T08, a tool call) had no measurable speed in any pass, so 29 prompts were paired.

**Deviations and problems found after the run** (appended to the plan):
1. Tool-call replies without streamed thinking arrive in 1-2 chunks, so their speed is undefined or absurd. The locked ranking is unaffected (median of 3 passes); recomputed with only >= 3-chunk requests it is the same 1.616. Two locked side tables were inflated by single requests (vLLM pass 3 block speed 62.6 instead of 45.0; vLLM per-stream speed at 2 and 4 requests 49.6 and 34.7 instead of 35.9 and 24.6). The README uses the corrected values; `code/e2_speed/posthoc_e2.py` computes them.
2. vLLM's passes differed (45.1, 37.8, 45.0 tok/s) at the same clocks; cause unknown.
3. A very short request (about 0.6 s) had no power sample, so three blocks have no tokens-per-joule value.
4. The SGLang DFlash2 setting ran its KV cache in BF16 (the engine's choice for this drafter; the other SGLang settings used FP4, vLLM FP8). The plan had said "possibly BF16, as logged".

## E3: accuracy and time per correct answer on VRB-100

**User decisions before locking:** VRB-100, all 100 problems, cap 65,536 tokens (2026-12-05); both E2 picks, the model card's sampling, 4 requests at a time (2026-12-06).

**Design.**
- Problems: VRB-100 v1.0.0, 100 problems (public 40, private dev 20, private holdout 40; the 5 calibration problems not used). Messages as VRB builds them: its system prompt plus the problem, no extra line. Order: VRB's order seed 7919; problems 1-50 are group 1, 51-100 group 2.
- Blocks in ABBA order: vLLM group 1, SGLang group 1, SGLang group 2, vLLM group 2; one fresh server per block, warm-up not counted.
- Sampling: temperature 1.0, top_p 0.95, top_k 20, reasoning effort high; the same seed per problem on both engines.
- Cap 65,536 tokens; 5,400 s per problem, chosen so that the token cap, not the clock, cuts long answers on both engines (vLLM's expected 4-request speed would have needed about 44 minutes for a full cap).
- 4 requests at a time, closed: each problem once, a block ends when its last problem ends.

**Scoring.** VRB's scorer, strict: exactly one line `FINAL: <JSON>`, and it must be the last line; type, order and value must equal the key. Invalid, missing and timed-out count as wrong.

**Tests.**
- Accuracy: exact two-sided McNemar test on the discordant problems; 95% interval of the accuracy difference from 10,000 paired bootstrap resamples of problems (seed 2026).
- Time per correct answer = the sum of the 100 per-problem times (request sent to last byte, 4 requests sharing the GPU) / correct answers. Ratio vLLM / SGLang, interval from the same resamples. **"X is faster per correct answer":** the slower one's time / X's >= 1.05 and the interval's lower bound > 1.00 (the E2 rule).
- **Recommendation:** the one faster per correct answer, unless it is less accurate with p < 0.05 (then the other, with the trade-off stated); if neither is faster, the more accurate one at p < 0.05, otherwise a tie. If E3 and E2 disagree, report both and base the practical advice on time per correct answer.
- Power, written in advance: with 100 problems only large accuracy differences are detectable (20 discordant problems need 15:5 for p < 0.05).

**Stop rules.** A server that does not start: wait until the GPU is free, retry once with the same config, then stop. A server or connection error, the memory guard, or a dead container: stop after that block. A problem over the time limit counts as wrong. None of these fired.

**Result** (appended to the plan after the run): vLLM 47/100, SGLang 44/100; 9 problems only vLLM got right, 6 only SGLang; McNemar p = 0.607; SGLang - vLLM = -3.0 points (95% -11.0 to +5.0). Minutes per correct answer 54.32 and 51.31; vLLM / SGLang 1.059 (0.868-1.280). Neither is faster by the rule, neither more accurate: **a tie.** E2 had SGLang first; by the rule for disagreement both are reported and the practical advice follows time per correct answer.

**Deviations.** None. All four blocks finished 50/50 problems with no server errors, no time-outs and the memory guard silent. The decomposition of the time ratio, the cap-hit comparison and the overlap with the 27B reference were computed after seeing the results and are reported only.
