# Part 4, Phase 3: VRB-100 at concurrency 1, xhigh, no output cap


## Accuracy and minutes per correct answer (locked)

| config | correct | Wilson 95% | public /40 | dev /20 | holdout /40 | formal time h | min per correct (M) |
|---|---|---|---|---|---|---|---|
| B0 vLLM nightly, official FP8 + MTP 3 | **51/100** | 41–61% | 21 | 8 | 22 | 37.85 | 44.53 |
| B1 NInfer (DFlash2) | **57/100** | 47–66% | 21 | 11 | 25 | 14.67 | 15.44 |
| B2 Alssndr0 vLLM (NVFP4 + DFlash2) | **54/100** | 44–63% | 23 | 12 | 19 | 14.00 | 15.55 |
| B3 Hibana fast (3-bit experts) | **36/100** | 27–46% | 14 | 8 | 14 | 10.17 | 16.95 |

## B1, B2, B3 vs B0 (locked: exact McNemar, Holm over the three; bootstrap 20,000, seed 2026)

| config | only Bx / only B0 | p | Holm p | accuracy change, points (95%) | E = M(B0)/M(Bx) (95%) | screening |
|---|---|---|---|---|---|---|
| B1 NInfer (DFlash2) | 16 / 10 | 0.3269 | 0.6539 | +6 (-4, +16) | 2.88× (2.26, 3.69) | 优先进入下一阶段 (priority) |
| B2 Alssndr0 vLLM (NVFP4 + DFlash2) | 17 / 14 | 0.7201 | 0.7201 | +3 (-8, +14) | 2.86× (2.16, 3.79) | 优先进入下一阶段 (priority) |
| B3 Hibana fast (3-bit experts) | 5 / 20 | 0.0041 | 0.0122 | -15 (-25, -6) | 2.63× (2.00, 3.36) | 暂不优先 (not prioritised) |

Screening is not a proof of "no quality loss"; a single run per config (PLAN.md).

## Sensitivity (v2b, PLAN.md 2026-12-19): failed attempts of a stopped segment counted

The table above counts the item a stopped segment was resumed from with its rerun only (primary). Here the stopped segment's failed attempts and restart on that item are added to its time (as the retry rule counts a retry); same 20,000 resamples.

| config | item(s) with added time | added min | M | E = M(B0)/M(Bx) (95%) | screening |
|---|---|---|---|---|---|
| B2 Alssndr0 vLLM (NVFP4 + DFlash2) | VRB-P038 | 52.4 | 16.52 | 2.70× (1.97, 3.66) | 优先进入下一阶段 (priority) |

## Time (reported)

| config | segments | wall time h | startup s (median) | boot + warm-up s (median) | restarts | first-attempt success | items with a second attempt |
|---|---|---|---|---|---|---|---|
| B0 vLLM nightly, official FP8 + MTP 3 | 4/4 | 38.14 | 196.4 | 234.7 | 0 | 100/100 | 0 |
| B1 NInfer (DFlash2) | 4/4 | 14.71 | 21.6 | 38.8 | 0 | 100/100 | 0 |
| B2 Alssndr0 vLLM (NVFP4 + DFlash2) | 4/4 + 1 resumed | 15.10 | 143.9 | 155.3 | 1 | 99/100 | 1 |
| B3 Hibana fast (3-bit experts) | 4/4 | 10.29 | 95.8 | 104.8 | 0 | 100/100 | 0 |

## Stopped and resumed segments (v2b, PLAN.md 2026-12-19; reported)

Wall time, restarts, first-attempt success, items with a second attempt and GPU energy include the failed attempts; the locked formal time does not (sensitivity line above).

| config | block | stopped on | finished before | failed attempts (s, output tokens, finish, error) | restart s | added s | resume: done, stopped | resume boot + warm-up s | rerun: output tokens, finish, status |
|---|---|---|---|---|---|---|---|---|---|
| B2 Alssndr0 vLLM (NVFP4 + DFlash2) | Q2 | VRB-P038 | 7 | 1594.0, 260483, None, True; 1401.5, 260484, None, True | 150.7 | 3146.2 | 18/18, None | 156.7 | 206681, stop, wrong |

## Speed, tokens and energy (reported; tokens as the engine reports them)

| config | mean tok/s | output tokens / correct | median output tokens | window hits | GPU kJ / correct |
|---|---|---|---|---|---|
| B0 vLLM nightly, official FP8 + MTP 3 | 50.2 | 134182 | 53872 | 5 | 84.8 |
| B1 NInfer (DFlash2) | 111.9 | 103605 | 48802 | 1 | 33.6 |
| B2 Alssndr0 vLLM (NVFP4 + DFlash2) | 129.4 | 120683 | 54022 | 2 | 32.2 |
| B3 Hibana fast (3-bit experts) | 179.6 | 182539 | 55788 | 2 | 40.2 |

## Speed by output position (reported: tok/s over the 4,096 tokens from each start, median over the replies that got that far; * = from the character timeline scaled to the token count)

| config | from 4K | from 16K | from 64K | from 128K | from 200K |
|---|---|---|---|---|---|
| B0 vLLM nightly, official FP8 + MTP 3 | 44.0 (n=88) | 46.2 (n=74) | 49.0 (n=36) | 58.7 (n=12) | 60.2 (n=7) |
| B1 NInfer (DFlash2) | 113.6* (n=89) | 103.2* (n=75) | 110.0* (n=35) | 134.8* (n=8) | 130.2* (n=1) |
| B2 Alssndr0 vLLM (NVFP4 + DFlash2) | 118.3 (n=85) | 118.6 (n=75) | 131.6 (n=39) | 141.5 (n=11) | 155.8 (n=3) |
| B3 Hibana fast (3-bit experts) | 182.0* (n=83) | 172.1* (n=76) | 183.8* (n=38) | 231.3* (n=11) | 229.2* (n=3) |

## How the others ended (reported; Part 3 codes)

| config | F01 wrong | F02 window | F03 timeout | F04 empty | F05 format | F06 error | F08 loop tag (on F02) | loop detector, all replies | window hits: zlib tail ratio median |
|---|---|---|---|---|---|---|---|---|---|
| B0 vLLM nightly, official FP8 + MTP 3 | 41 | 5 | 0 | 0 | 3 | 0 | 1 | 1 | 0.332 |
| B1 NInfer (DFlash2) | 41 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0.317 |
| B2 Alssndr0 vLLM (NVFP4 + DFlash2) | 40 | 2 | 0 | 0 | 4 | 0 | 0 | 0 | 0.301 |
| B3 Hibana fast (3-bit experts) | 56 | 2 | 0 | 0 | 6 | 0 | 0 | 0 | 0.179 |

## Groups (reported: correct answers)

| group | items | B0 | B1 | B2 | B3 |
|---|---|---|---|---|---|
| public | 40 | 21 | 21 | 23 | 14 |
| private (dev + holdout) | 60 | 30 | 36 | 31 | 22 |
| algorithm | 20 | 12 | 15 | 13 | 10 |
| error_insufficiency | 20 | 16 | 18 | 16 | 13 |
| logic | 20 | 8 | 10 | 9 | 8 |
| math | 20 | 11 | 11 | 13 | 5 |
| novel_rules | 20 | 4 | 3 | 3 | 0 |
| hard | 15 | 8 | 9 | 9 | 6 |
| very_hard | 40 | 18 | 22 | 18 | 15 |
| expert | 35 | 20 | 22 | 22 | 13 |
| extreme | 10 | 5 | 4 | 5 | 2 |

| config | output 0K–16K | output 16K–64K | output 64K–128K | output ≥ 128K |
|---|---|---|---|---|
| B0 vLLM nightly, official FP8 + MTP 3 | 19/22 | 21/36 | 9/29 | 2/13 |
| B1 NInfer (DFlash2) | 20/23 | 31/41 | 6/26 | 0/10 |
| B2 Alssndr0 vLLM (NVFP4 + DFlash2) | 16/21 | 27/38 | 8/30 | 3/11 |
| B3 Hibana fast (3-bit experts) | 11/20 | 20/40 | 5/28 | 0/12 |

## Phase 2 v probes (reported: gen tok/s of the three 2,048-token runs at each prompt length)

- B0 vLLM nightly, official FP8 + MTP 3: v-4k [62.69, 64.93, 66.88]; v-16k [63.66, 52.1, 47.72]; v-64k [61.58, 56.95, 47.65]; v-128k [63.53, 59.95, 45.89]; v-200k [65.53, 64.49, 46.83]
- B1 NInfer (DFlash2): v-4k [190.28, 203.57, 213.16]; v-16k [210.36, 216.97, 193.44]; v-64k [212.63, 180.9, 207.68]; v-128k [172.35, 175.17, 193.42]; v-200k [179.13, 194.91, 186.25]
- B2 Alssndr0 vLLM (NVFP4 + DFlash2): v-4k [193.22, 214.87, 238.09]; v-16k [209.32, 218.38, 203.43]; v-64k [230.36, 227.16, 207.06]; v-128k [217.54, 198.12, 212.83]; v-200k [202.01, 202.54, 205.04]
- B3 Hibana fast (3-bit experts): v-4k [301.06, 313.25, 313.78]; v-16k [283.64, 320.46, 285.88]; v-64k [277.85, 244.06, 294.58]; v-128k [278.29, 264.08, 261.45]; v-200k [245.29, 255.91, 185.45]

## Same server images as in Phase 2 (reported)

- B0 vLLM nightly, official FP8 + MTP 3: same
- B1 NInfer (DFlash2): same
- B2 Alssndr0 vLLM (NVFP4 + DFlash2): same
- B3 Hibana fast (3-bit experts): same

## B0 here vs Part 3 A3 (reported: same main weights; c1 + new MTP here, 22 clients + old MTP there)

- B0 51/100, Part 3 A3 62/100; only B0 8, only A3 19
