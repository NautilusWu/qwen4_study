# Reproduce

This folder uses the folders of Parts 1, 3 and 4 next to it (problems and scorer; the official setup's first run; the runs without tools and their rebuild script). Keep them side by side, as in the repository.

## What can and cannot be reproduced

| | How |
|---|---|
| Every table of the README and everything the locked analysis printed, from the published data | step 1 (no GPU) |
| The figures | `python3 figures/make_figures.py` (needs matplotlib) |
| The 40 public problems with the tool, on any of the setups | steps 2 to 4 (about an hour on the fast setups, three on the official one) |
| Our scores on all 100 problems | **not from this repository:** 60 problems are private, kept unseen for later comparisons |
| The 96 harder maths problems (plan D) | their numbers in step 1, from `data/arxivmath.csv`. The problems and answers are on Hugging Face, `MathArena/arxivmath-1026` (commit `6ce15613`) and `MathArena/arxivmath-1126` (commit `ffe9515f`), CC BY-SA 4.0; `problem_idx` is theirs. The runner is not included |
| The same text as ours | not to be expected: these engines do not repeat a text exactly, even with the same seed |

## 1. Recompute everything

```bash
scripts/recheck.sh
```

Python 3.10 or later, standard library only, about a minute. It rebuilds the run folders from the published data, runs the locked analysis code unchanged on them and compares every line with what that code printed during the study. Expected: seven lines ending in `all match`. `python3 code/tables.py` prints everything.

What needed the scripts and replies themselves (what the scripts import, how they failed, answers in a wrong form) was counted when `data/` was built and is in `data/scripts.json`.

## 2. Start a server

Any of the setups of [Part 4's REPRODUCE.md](../qwen4-spark-optimized-inference/REPRODUCE.md), one at a time, nothing else on the GPU. Its commands for the official FP8, the Dec 11 recipe and our two changed recipes already turn on tool calls (`--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4`); a different server needs its own equivalent.

## 3. Build the sandbox

```bash
docker build -t vrb-python-sandbox:1 sandbox
```

Python 3.12 with numpy 2.1.0, scipy 1.18.1, sympy 1.14.0, networkx 3.6.1, pandas 2.2.3 and mpmath 1.3.0 from PyPI. The download is about 73 MB, the image 538 MB.

Our runs used the same package versions and Python 3.12.3 in a much larger image we already had; this one has Python 3.12.14. To see whether that matters, we ran all 1,354 scripts of our three full runs again in both images (2026-12-29):

- The exit code was the same in both images for all 1,354.
- 1,340 printed the lines they had printed during the runs, in both images. (Not compared: printed times, memory addresses, library paths in error messages, and whether an error message comes before or after the last printed line.)
- The other 14 behave alike in both images: 13 print something that changes from run to run, such as the order of a set or random numbers. One now prints the same in both images, but not what it printed during our run.

## 4. The 40 public problems with the tool

```bash
python3 code/run_vrb_public_tool.py --url http://127.0.0.1:8000 --model qwen4-35b-a3b --out results/mine --cpuset 0-4,10-14
```

- It sends the same requests as our runs: system prompt, tool, order, seeds, sampling, window, sandbox limits, and the same handling of calls in a wrong form. We compared it with the code of our runs on a stand-in server, twelve kinds of dialog, request by request: identical.
- `--cpuset 0-4,10-14` keeps the scripts on the Spark's slow cores, as in our runs; leave it out on another machine. `--ids VRB-P013,VRB-P009` runs a subset, `--run 5` takes new seeds.
- Our public scores with the tool: official FP8 34/40, B2-opt 37 (35 in the pilot), Dec 22 recipe with our drafter 35. Expect yours to differ by a few problems.
- **For speed, leave out the 21 public problems our drafter was trained on** (list at the top of the script) if you test a setup that uses it.
- It writes everything the model wrote into `results/mine/dialogs.jsonl`.

### Our check

On 2026-12-29 we ran the script from a fresh copy of the repository with `--ids VRB-P010,VRB-P023,VRB-P007` (short problems, not among the drafter's training problems), against servers started with the commands of our runs. The scripts ran in the image of our runs, in the last row in the one from step 3.

| Setup | Correct | Scripts | Output tokens | Tokens per second | Minutes | Our run on these three |
|---|---|---|---|---|---|---|
| Dec 22 recipe + our drafter | 3/3 | 6 | 12,136 | 197.8 | 1.1 | 3/3, 9,105 tokens, 0.8 minutes |
| B2-opt | 2/3 | 8 | 17,163 | 162.5 | 1.8 | 3/3, 17,211 tokens, 1.8 minutes |
| Official FP8 | 3/3 | 5 | 9,195 | 49.6 | 3.2 | 3/3, 9,671 tokens, 3.3 minutes |
| Dec 22 recipe + our drafter, sandbox image from step 3 | 3/3 | 3 | 7,992 | 197.6 | 0.7 | 3/3, 9,105 tokens, 0.8 minutes |

B2-opt's miss was an answer with a missing closing bracket. No request failed.

## 5. The runs as made

- `code/speed_research/pipeline_2026-12-27/pipe.py`: the pilot, the sandbox and the loop. `tools100/run_tools.py`: B2-opt on all 100 problems. `tools_setups/run_setups.py`: the official FP8 and the Dec 22 setup.
- `analyze_tools.py`, `tools100/analyze.py`, `tools_setups/analyze_setups.py`: the locked rules. `power.py`: what the rules can see. `check_*.py`: after the runs.
- The runners need the whole VRB-100 with its private parts, Part 4's code and lock files that are not published. They are here so that the exact procedure can be read.

## Versions

| Component | Version |
|---|---|
| Servers, checkpoints, drafter | as in [Part 4](../qwen4-spark-optimized-inference/REPRODUCE.md#versions); the official FP8 `96ea0a85`, Alssndr0's recipes `dceb73b` (under B2-opt) and `44dfead` |
| Sandbox | Python 3.12.3 in our runs, 3.12.14 in the image from step 3; numpy 2.1.0, scipy 1.18.1, sympy 1.14.0, networkx 3.6.1, pandas 2.2.3, mpmath 1.3.0 |
| VRB-100 | v1.0.0; sha256 of the public files in [Part 1's LICENSES.md](../qwen4-spark-fp8-engines/tasks/vrb100_public/LICENSES.md) |
| Machine | DGX Spark (GB10), kernel 7.0.0-1019-nvidia, driver 580.178.04, Python 3.12.3 |
