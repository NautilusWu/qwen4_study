# Public speed prompts (Qwen4 series, Part 1)

Draft of 2026-12-04, written before any model saw these prompts. Nothing here has been tuned on model outputs.

They are used to measure how fast an engine generates, not how accurate a model is. The checks only catch an engine that writes garbage (Part 1, E1); they are not a benchmark score.

## Contents

| Set | Prompts | Split | What it measures |
|---|---|---|---|
| `short/prompts.jsonl` | 40: code 8, math 8, English writing 8, Chinese 8, tool calling 8 | ids 01-02 of each category are the tuning split (10), 03-08 the test split (30) | single-stream and concurrent generation speed |
| `longctx/longctx.jsonl` | 12: 4 kinds × documents of about 8K, 32K and 128K tokens | all test | prefill speed, time to first token, generation speed at depth |

**Short prompts:**
- **code:** Python 5, C++ 2, SQL 1. Practical tasks: HTTP header parsing, identifier case conversion, chmod, pagination labels, log roll-up, Base64, UUID normalization, a SQL report.
  - Each has tests, a reference solution and a wrong solution.
- **math:** physics, geometry, statistics, number theory, a recurrence, and a meeting-point problem.
  - Every answer is computed by program in `build_short.py`, and was also checked by hand or by an independent method.
- **writing:** explanations, release notes, a design document, a summary of a given passage, an email, a comparison table, a short story.
  - The check is only language and a broad length range.
- **chinese:** three short reasoning problems with answers computed by program, a translation, a letter, a course outline, and two explanations.
- **tool:** OpenAI-style `tools`. The prompts cover single calls, parallel calls, a call with date arithmetic, two prompts that continue after a tool result, and one prompt where no tool should be called.
  - The check looks at the parsed `tool_calls`.

**Long-context prompts** are synthetic and generated from fixed seeds:
- `log`: server logs; count one service's ERROR lines in a time window.
- `code`: a Python package; evaluate a function whose constants live in three different modules.
- `table`: a CSV of orders; sum one customer's orders in one region and month.
- `notes`: weekly meeting notes; find a project's final launch date after two changes. A project with a similar name is mixed in as a distractor.

The document comes first and the question last. The speed runner adds a random `Session nonce` line at the start of every request, so that no engine can reuse a cached prefix between repeats.

## How they were made and checked

- `short/build_short.py` holds every prompt and computes every reference answer, then writes `prompts.jsonl`.
- `short/check_short.py` runs, for each code prompt, the reference solution (it must pass) and the wrong solution (it must fail), in an offline Docker sandbox (`--network=none`). The SQL query runs in Python's `sqlite3`. Result: all 8 references pass and all 8 wrong solutions fail.
- `longctx/make_longctx.py` generates the documents.
  - The record counts were calibrated with the checkpoint's `tokenizer-compat/tokenizer.json`, using the `tokenizers` package, with no remote code (`longctx/calibrate.py`).
  - Measured lengths are 7,748 to 8,385, 31,878 to 32,393, and 126,990 to 128,732 tokens.
- `longctx/verify_longctx.py` recomputes every answer from the prompt text alone, as an independent check: 12/12 match.
- **No overlap with the author's private test sets** (checked privately by program; the private sets are not published):
  - shared word 8-grams and character 30-grams are at most 4.7% of any public prompt;
  - the problem families were also checked against the private task names and texts, and the overlapping ones were replaced before this version.

## Files and hashes (sha256)

```
40fe4ffdbf79590b7283e26d824bd1206d5e11b22700f69e37cd8167863f38f8  short/prompts.jsonl
44638fe752125a03a70cfa0a18307a276a6bc7a806c7b2a0b1f1ecea78e663ce  short/build_short.py
6a21c886a66835dee8bb7cc9d49efd46d050401dd5315acf5fc9f106280265b8  short/check_short.py
ccf8a15094c9829ac72fbc2f950a20b0638b22c79681f1e7ed66cc1d6339a1de  longctx/longctx.jsonl
a821f8a2353de929db73a3517c520581f7c9a3dc58702dc25e8adff65b16eb70  longctx/make_longctx.py
8674bf6819a6a81086953a855ff1d72dd51356215fe8d6c773241826cbd5ee00  longctx/calibrate.py
4ac4cf78c542ed91f8cbfe611918aab14d65fb2d8f7dcd087b80e14c820bc274  longctx/verify_longctx.py
```

These hashes are a draft. The final ones are locked together with the E2 plan.
