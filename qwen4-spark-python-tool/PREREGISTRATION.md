# Pre-registration

Four plans, one after the other. This file is an English summary of the Chinese originals; the hashes are of the original files as locked.

How the locks worked: before a run, the plan and every file the run used (code, scorer, problems, the reference results it is compared with) were listed with their sha256. The run script checked the list at the start and at the end. All checks passed. Results were appended to the plans only afterwards, below the locked text, which was never edited.

| Plan | Locked (2026, local time) | Lock file sha256 | Locked plan sha256 | Files in the lock |
|---|---|---|---|---|
| A. Pilot: B2-opt with the tool on the 40 public problems | 12-27 16:11 | `fe2834a9b4557ec425610e4555b80a1b4aab5a567580001bf3ea0ae9e9dc9bce` | `dabb5e55b5b374d4e459a8eb73ffef5c005ba132827f21744ab80cffc30f2664` | 8 |
| **B. B2-opt with the tool on all 100** | 12-28 02:25 | `1e31f9ddc10baa7e4a047483b46fa276af3c33a6f325338430e948272af9d96a` | `75c66bf85a32fd386e1c8c0ac88d42d43de48072ebd48e848bba34167fa4115a` | 70, plus B2-opt's own lock |
| **C. The official FP8 and the Dec 22 setup with the tool on all 100** | 12-28 13:08 | `f80ea9f4a65ae2b21e5c182c12a44196d4b60f728a925f326232ee66d58c3c7d` | `22c63c5593326707eee42338f8ac86cc3a8a6265d31516e4d49e9771ef39a6c3` | 82, plus the locks of the three setups and of plan B |
| D. The Dec 22 setup with and without the tool on 96 harder maths problems | 12-29 17:15 | `2e7226ea5372c3254ddd83a86c8dc84206675624f3ce2e14eb2c5e9bf3d0fd28` | `2ff2045b57f5297f105400b8699f6da6df8ce1f942fe5308f91e1cb3d43e2b90` | 14 |

## Common to B and C

Only one thing changes against the runs without tools: the system prompt offers a Python tool instead of saying that there is none. Same servers and start commands, `xhigh`, temperature 1.0, top_p 0.95, top_k 20, window 262,144, the same 100 problems, order and four blocks of 25, each on a fresh server, one problem at a time. Seeds `seed_for(id, 4)`, used in no earlier run.

- **Sandbox:** a new container per problem, no network (checked), read-only, not root, 3 GB of memory, 4 slow cores, 120 seconds per script, a new interpreter per call. At most 200 rounds per problem.
- **A call the server could not read** and returned as plain text: the loop takes the last complete call out of the text; if there is none, it tells the model that the call could not be read.
- **A server failure:** new server, new sandbox, the problem again once, all time counts. A second failure stops the setup. Wrong answers, wrong forms and full windows are never retried.
- **Intervals:** 10,000 resamples of the problems, paired, 95%.
- **Times** only on the 79 problems the drafter of B2-opt and of the Dec 22 setup was not trained on, except where the official setup is compared with itself.

## A. Pilot

**Question.** Is a run on all 100 problems worth it? **Rule.** Yes, if at least 25 of the 40 public problems are right (23 and 26 without the tool) and the tokens per correct answer are at least 1.3 times fewer.

**Result.** 35 of 40, 4.75 times fewer tokens per correct answer (2.21–14.40): yes. One problem (VRB-P007) was lost because the server could not read a call and the pilot's loop took the text as the answer; plans B and C have the handling above. The same plan also covered start-up, several requests at once and a forced answer after very long thinking; they are not part of this article.

## B. B2-opt with the tool

**Rules (both main).**
1. **More correct:** all 100 problems, against the mean of the two runs without the tool (54 and 61). Confirmed if the lower end of the interval is above 0.
2. **Less time per correct answer:** the 79 problems, against B2-opt's run without the tool. Confirmed if the lower end of the ratio's interval is above 1.

**What rule 1 can see** (simulated before the run): a true gain of 10 points is confirmed in 50% of runs, 15 points in 84%, 20 points in 97%.

**Result.** 96 correct, +38.5 points (+29.5 to +47.0): **confirmed.** 1.30 against 11.51 minutes, 8.86 times less (6.29–12.82): **confirmed.** Only the tool run right on 43 and 36 problems, only the run without on 1 and 1. No server failure, no deviation.

## C. The official FP8 and the Dec 22 setup with the tool

**Three differences in the runner against plan B:** a script's output that no longer fits into the window ends the problem as "window full" (the official server refuses longer prompts; it never happened); an HTTP 4xx stops the setup; the times of every request are kept, for the machine check.

**Official FP8. Both needed for "the gain holds on the official checkpoint and engine":**
1. more correct than the mean of its two runs without the tool (62 and 51), interval above 0;
2. less time per correct answer than Part 4's run without the tool, all 100 problems, interval above 1.

**The Dec 22 setup. All three needed to suggest it instead of B2-opt when the tool is used:**
1. at least 92 correct (B2-opt's 96 minus 4);
2. at most 3 problems without an answer (9 and 6 without the tool);
3. faster on the usual problem: geometric mean over the 79 problems of the time ratio B2-opt / Dec 22, interval above 1.

Rule 3 uses the geometric mean because the time per correct answer hangs on one or two very long problems: B2-opt twice on the same 40 problems gives a ratio of 0.91 (0.52–1.73) there and 1.07 (0.86–1.34) for the usual problem. The time per correct answer is reported as well.

**What the rules can see** (simulated before the run):

| | True value → chance to pass |
|---|---|
| Official, more correct | 10 points → 48%; 15 → 81%; 20 → 97% |
| Dec 22, at least 92 correct | 96% → 98%; 94% → 85%; 90% → 32%; 88% → 14%; 85% → 3% |
| Dec 22, at most 3 without an answer | 1.5% → 94%; 7.5% (as without the tool) → 5% |
| Dec 22, faster on the usual problem | 1.1 times → 20%; 1.2 → 59%; 1.3 → 88% |

**Checked before the lock** (none of it counts): all three servers build the same prompts; calls written wrong on purpose are handled; the official server ends a reply correctly at the last token of the window; the whole script ran end to end with other seeds; the analysis reproduces plan B's numbers.

**Results.**

| Rule | Result | Outcome |
|---|---|---|
| Official 1 | 90 against 62 and 51: +33.5 points (+24.5 to +42.0) | more correct |
| Official 2 | 4.77 against 44.53 minutes: 9.34 times less (6.18–14.96) | less time |
| **Official** | | **confirmed** |
| Dec 22, 1 | 92 correct | passed, exactly on the line |
| Dec 22, 2 | 0 without an answer | passed |
| Dec 22, 3 | 1.30 times faster (1.11–1.53) | passed |
| **Dec 22** | | **suggested for use with the tool** |

No server failure, no refused request, no deviation. Time per step against the same setups' runs without the tool: −0.10% (Dec 22), −0.68% (official); the plan asked for a look at the cause beyond 2%.

**After the run (reported only).** The numbers on the 79 problems for both sides, the table of tool and engine, the 21 problems and the check with one run left out, how scripts failed, and the split of the 1.30 into engine and shorter replies were all computed after the results were known. The answers in a wrong form were looked at, and none was rescored in any table.

## D. Harder maths: the Dec 22 setup with and without the tool

Added after the rest of this article was written. **Problems:** the 47 of October and the 49 of November 2026 of MathArena's ArXivMath, with final answers taken from new research papers.

**Questions and rules.**
1. **Does the tool change the number of correct answers?** Exact two-sided McNemar test on the paired problems, confirmed below 0.05.
2. **Is this set suited to compare models?** Only if the setup solves 10 to 80 of the 96 with the tool.

**The run.** Setup, sampling, tool, sandbox limits and the handling of unreadable calls as in plan C, with the sandbox image published here. Three differences: both arms on one server with twelve replies at a time, each problem's two arms next to each other and with the same seed; a KV cache of 28 instead of 43 GiB, to leave memory for the sandboxes; and `Put your final answer within \boxed{}.` after each problem, in both arms. A full window counts as not solved.

**Grading.** MathArena's own judge prompt, answered by Qwen4 on the same machine, three votes per answer, without knowing the arm. The judge first had to grade 192 answers written before the run, one right in other words and one slightly wrong per problem; it would have been dropped below 92 of 96 on either side. All final answers were also graded blind by a second model, whose verdict counts where the two differ.

**What rule 1 can see** (computed before the run, if 4% of the problems are solved only without the tool): 13 more problems with the tool are confirmed in 82% of runs, 8 more in 42%, 4 more in 13%.

**Result.** With the tool 8 of 96, without 4: 6 only with it, 2 only without it, 2 with both, p = 0.29, +4 problems (−1 to +10). **Rule 1: not confirmed. Rule 2: not suited,** 8 is below 10. October 5 against 2 of 47, November 3 against 2 of 49. The judge was right on 192 of 192 known answers, and the two gradings agree on all 168 final answers. No server failure, no deviation.

**After the run (reported only).** With the tool, 19 replies filled the window, against 4 (p = 0.0015), and 15 ended in a loop, against 1 (p = 0.0005). A loop here means that at least half of the last 40,000 characters are sentences that came word for word before. Six of the 15 had not run a single script. The cause is unknown.
