# Part 5: What happens when a local 35B model gets a Python interpreter: 61 → 96 of 100 hard problems

[Part 4](../qwen4-spark-optimized-inference/) made Qwen4-35B-A3B on one DGX Spark up to 3.9 times faster and still needed about 12 minutes per correct answer on hard reasoning problems. The model did every search, every count and every simulation by hand, in its thinking. This part gives it a Python interpreter without network and changes nothing else.

- **The same 100 problems** (VRB-100), the same thinking level (`xhigh`), the same sampling, one request at a time.
- **Three setups:** the official FP8, and the two faster ones Part 4 recommends.
- The plans and rules were locked before each run (sha256, [PREREGISTRATION.md](PREREGISTRATION.md)).

## Results

Each cell: without tools → **with Python**.

| | Official FP8, vLLM nightly | B2-opt (Dec 11 recipe + our changes) | Alssndr0's Dec 22 recipe + our drafter |
|---|---|---|---|
| Correct of all 100 (two runs without tools) | 62, 51 → **90** | 54, 61 → **96** | 55, 55 → **92** |
| **On the same 79 problems:** | | | |
| Correct of 79 | 48, 40 → **72** | 40, 47 → **77** | 42, 46 → **73** |
| Minutes per correct answer | 43.2 → **3.9** | 11.5 → **1.3** | 11.6 → **1.0** |
| Median time for a problem | 1,150 → **133 s** | 320 → **50 s** | 286, 329 → **36 s** |
| Longest problem | 74 → **31 min** | 22 → **8 min** | 22 → **6 min** |
| Output tokens per correct answer | 129,394 → **11,316** | 104,913 → **11,077** | 140,188, 136,058 → **9,472** |
| Tokens per second | 49.9 → 49.3 | 151.9 → 148.2 | 195.6, 200.9 → 178.5 |

The 79 are the problems our drafter was not trained on; it has memorized the other 21, so times and speeds use only the 79. The one exception is the official setup compared with itself on all 100, because it does not use our drafter. B2-opt's two runs without tools are the Dec 11 recipe and B2-opt itself, which write the same distribution; its times are B2-opt's own. The official setup's times are from Part 4; Part 3's run (62) had 22 requests at once.

![Correct answers and minutes per correct answer, without and with the tool](figures/with_and_without.png)

**What was tested, and the outcome:**

| Question (rule locked before the run) | Result |
|---|---|
| Does B2-opt solve more with the tool? All 100 problems, against the mean of the two runs without | **Yes, +38.5 points** (95% +29.5 to +47.0) |
| Does it need less time per correct answer? The 79 problems | **Yes, 8.9 times less** (6.3–12.8) |
| Does the gain hold on the official checkpoint and engine? More correct and less time per correct answer, both on all 100 | **Yes: +33.5 points** (+24.5 to +42.0) and 4.8 instead of 44.5 minutes, **9.3 times less** (6.2–15.0) |
| With the tool, is the Dec 22 setup the better choice than B2-opt? At least 92 correct, at most 3 without an answer, and faster on the usual problem | **Passed, just:** 92 correct, 0 without an answer, 1.30 times faster (1.11–1.53) |

## This is a different test from Parts 1 to 4

- **VRB-100's protocol tells the model "You have no tools".** We replaced that sentence. A score here is "VRB-100's problems with a Python tool", not a VRB-100 score. It may be compared with the same setup without the tool, and with setups that have the same tool. **Do not rank it against scores without tools,** ours or anyone's.
- **The model writes every script itself.** The sandbox has no network, no copy of the problems and no answers. None of the 1,354 scripts that ran in the three runs used the network or a system command.
- **What is measured is the model plus an interpreter:** the smallest possible agent. Coding agents work the same way, with more tools and longer prompts. We did not measure one here.

## How much is the tool, how much the engine

Minutes per correct answer on the same 79 problems:

| | Without tools | With Python | Gain of the tool |
|---|---|---|---|
| Official FP8 | 43.2 | 3.9 | 11.0 times (7.2–17.4) |
| B2-opt | 11.5 | 1.3 | 8.9 times (6.3–12.8) |
| **Gain of the engine** | 3.8 times (3.0–4.8) | 3.0 times (2.5–3.6) | **both together: 33 times** (23–51) |

- **This is correct answers per hour of the whole system, not GPU speed.** B2-opt writes about 3 times as many tokens per second as the official setup, with the tool or without.
- **The two gains are not fixed shares.** Each depends on whether the other is there. Whether the tool really helps the official setup more than B2-opt cannot be told from these runs (11.0 against 8.9; ratio 1.24, 0.95–1.68).
- **The official run without tools was an unlucky one:** 51 correct, against 62 in Part 3. With the answers of both runs it needs 36.5 minutes per correct answer, not 43.2, and the two gains together are 28 times (20–40).

## Why it helps so much

- **It writes about a tenth of the tokens per correct answer.** A search over thousands of cases costs a 40-line script instead of pages of thinking.
- **It gets more right,** most of all on problems with newly invented rules (3 to 6 of 20 before, 14 to 18 with the tool), then logic and math. Finding an error or a missing condition was mostly solved before.
- **No reply ran away.** Without tools, 26 of the 600 replies thought until the 262,144-token window was full and had no answer. With the tool, 0 of 300. (On much harder maths this was the other way round: see [Limitations](#limitations).)

![Correct answers by category](figures/by_category.png)

**Problems that were out of reach.** 21 problems were not solved in any of the six runs without tools. With the tool, B2-opt solved 19 of them, the Dec 22 setup 18, the official one 16. We picked these 21 after seeing the results, so some of that could be luck. As a check, take one of the six runs out: of the problems the other five all missed, it solved 4 of 130. Luck explains little of it.

**Not every problem gets faster.** With B2-opt, 6 of the 79 took longer with the tool, and 26 took less than a tenth of the time.

![Time per problem without and with the tool](figures/per_problem_time.png)

## How the model uses it

- **On every problem:** a median of 3 scripts, at most 58, each about 40 lines long. The first reply, thinking and script together, is about 1,800 tokens. The prompt only says that code may be faster or more reliable than working by hand.
- **Mostly brute force.** About half of the scripts import `itertools`; `sympy` is in 3%.
- **Writing is still 86 to 97% of the time,** so a faster engine is worth as much as before. Scripts took 2 to 3% on two setups and 13% on the Dec 22 one, where four problems ran slow searches of 84 to 181 seconds.
- **Scripts fail and get fixed:** 37 of 450 (B2-opt), 50 of 451 (official) and 73 of 462 (Dec 22) ended with an error, mostly ordinary Python mistakes. The model reads the message and tries again.

## Which setup to use with the tool

By the locked rule, **Alssndr0's Dec 22 recipe with our drafter**: 36 seconds for the usual problem, about 1 minute per correct answer. Three things to know before you choose it:

- **It passed exactly on the line.** One correct answer fewer would have failed. It solved 4 fewer than B2-opt (−9 to +1 points; only one of the two right: 1 against 5 problems, p = 0.22), which is not a confirmed difference and no proof of an equal score.
- **Only part of the 1.30 is certain to stay:** 1.19 times (1.16–1.21) comes from the engine. The rest came from shorter replies in this run, and without tools this setup writes longer replies, not shorter ones.
- **Its scripts fail more often:** on 44 problems, against 28 for B2-opt (p = 0.02; noticed after the run).

**B2-opt is the choice if a wrong answer costs you more than waiting a little longer.** It is also our reference for further work, because it has the most evidence behind it.

## What went wrong

- **Calls in the wrong form.** In 9 of 300 problems the first call was unreadable or named a tool that does not exist; the server then returns it as plain text or with empty arguments. Our loop reads such a call from the text if it is complete, and otherwise tells the model that it could not be read. Seven of the nine problems ended with the right answer.
- **One problem was lost that way** (official, VRB-H039): after the unreadable call the model wrote its script as plain text and stopped. The loop took that as the answer. If you build your own loop, remind the model once when a reply has neither a call nor an answer.
- **Two answers were written twice** with a stray `</think>` in between. VRB's rules count that as invalid. One of the two was right; the official setup would have 91.
- **Three problems were missed by all three setups:** VRB-D017, VRB-P030, VRB-P035.

## Conditions

- **Machine and servers:** exactly those of Part 4, with the same start commands. For the official and the Dec 22 setup the script compared every argument with Part 4's records before each start; for B2-opt the lock covers its start script. Machine check: the time per step was −0.1% (Dec 22) and −0.7% (official) against the runs without tools.
- **The prompt** differs only in the sentence about tools and in the tool's description; the servers of all three setups turn it into the same tokens (checked on 548 prompts: token by token for two of them, by length for B2-opt).
- **Seeds:** new ones, `seed_for(id, 4)`, the same for the three setups. Four blocks of 25 problems, each on a fresh server.
- **Sandbox:** a new container per problem; no network (checked every time), read-only, no privileges, 3 GB of memory, 4 of the slow cores, 120 seconds per script, a fresh interpreter for every call; numpy, scipy, sympy, networkx, pandas.
- **Time per problem** runs from sending the first request to the last token of the answer, scripts included. Starting the sandbox (about a second) is not counted.
- **Dates:** a pilot with B2-opt on the 40 public problems on 12-27, B2-opt on all 100 on 12-28 at night, the Dec 22 setup and the official one on 12-28 during the day, the harder maths from 12-29 to 12-30.

## Limitations

- **Every VRB problem has an answer that a program can compute. That is the best case for this tool.** We did not test writing, knowledge or judgement; expect far less there.
- **On much harder maths the gain is not confirmed.** On 96 research-level problems (MathArena's ArXivMath, October and November 2026) the Dec 22 setup solved 8 with the tool and 4 without: 6 only with it, 2 only without it, p = 0.29. The tool also had a cost there: 19 replies filled the window without an answer, against 4 without it, and 15 ended up repeating the same text word for word, against 1 (noticed after the run, cause unknown). Results per problem: [data/arxivmath.csv](data/arxivmath.csv).
- **With the tool these 100 problems are nearly used up.** At 90 to 96 correct they can only show large losses, not small differences between good setups.
- **One run per setup with the tool,** not interleaved. The same setup on the same 40 public problems scored 35 in the pilot and 37 in the full run.
- **The 40 public problems may be in training data,** and the pilot had used them. On the 60 private ones the setups solved 56, 59 and 57, against 30 to 36 without the tool.
- **One request at a time.** With several at once, scripts and server compete for the same machine.

## Use it yourself

```bash
docker build -t vrb-python-sandbox:1 sandbox
python3 code/run_vrb_public_tool.py --url http://127.0.0.1:8000 --model qwen4-35b-a3b --out results/mine
```

The system prompt and the tool description are at the top of [run_vrb_public_tool.py](code/run_vrb_public_tool.py), which is also a complete, small example of the loop (standard library only). [REPRODUCE.md](REPRODUCE.md) has the servers' commands. **The scripts are code nobody has read: keep them in a container without network and without your files.**

## Files

| Path | Content |
|---|---|
| [PREREGISTRATION.md](PREREGISTRATION.md) | the four plans: hashes, rules, results |
| [REPRODUCE.md](REPRODUCE.md) | rebuild every number without a GPU; run the 40 public problems with the tool |
| [data/tool_runs/](data/tool_runs/) | every request of every problem with the tool: tokens, times, scripts' seconds and exit codes, results by problem id |
| [data/scripts.json](data/scripts.json), [data/segments.json](data/segments.json), [data/server_lines.csv](data/server_lines.csv) | what the scripts import and how they failed (counts); start-up and memory per block; the servers' speculative-decoding lines |
| [data/arxivmath.csv](data/arxivmath.csv) | the 96 harder maths problems, with and without the tool: result, window, loop, tokens, scripts by problem number |
| [data/as_run/](data/as_run/), [data/readme_numbers.json](data/readme_numbers.json) | what the locked analysis printed; the other numbers of this page |
| [code/](code/) | the runners and analyses as run ([differences](code/AS_RUN_DIFFERENCES.md): local paths only), `tables.py`, `extra_numbers.py`, `run_vrb_public_tool.py` |
| [sandbox/Dockerfile](sandbox/Dockerfile) | the interpreter's image |
| [figures/](figures/), [scripts/recheck.sh](scripts/recheck.sh) | the figures and their script; rebuild everything from the published data and compare |

The runs without tools are in Part 3's and Part 4's data. This folder has no problem texts, replies or scripts of the private problems, and no third-party code; the sandbox image installs numpy, scipy, sympy, networkx, pandas and mpmath from PyPI.

Code: MIT ([LICENSE](LICENSE)).
