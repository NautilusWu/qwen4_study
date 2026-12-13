# Differences between the published code and the code as run

The Part 2 code here is the code that ran, copied unchanged except for the lines below. They replace local paths
(set them with environment variables, or they now point at the Part 1 folder next to this one) and one docstring
line that named a local folder.

In both configs (`code/configs/*.json`) the host side of each `-v` mount was written out; it is now `${HF_DIR}`
(Hugging Face cache, with `hub/` inside) or `${TF_CACHE_DIR}` (TensorFold kernel cache). Part 1's
`code/harness/engines.py` expands them when it starts a container.

The runner imports Part 1's code as published in `../qwen4-spark-fp8-engines/code/` (`e3_quality/run_e3.py` and
the harness). Part 1 ran the same files; its own differences are listed in its `code/AS_RUN_DIFFERENCES.md`.

**`code/run_p2e1.py`**

```diff
- Outputs contain model text on private items: write them only under <local folder>/.
+ Outputs contain model text on private items: write them only to a private folder.
```

**`code/run_p2e1.py`**

```diff
- P1 = Path('<local path>')
+ P1 = Path(__file__).resolve().parent.parent.parent / 'qwen4-spark-fp8-engines' / 'code'   # as run: the local Part 1 folder (same e3_quality/ layout)
```

**`code/analyze_p2e1.py`**

```diff
- import csv
- import json
+ import csv
+ import json
+ import os
```

**`code/analyze_p2e1.py`**

```diff
- E3 = Path('<local path>')
+ E3 = Path(os.environ.get('E3_DIR', 'E3_DIR_not_set'))   # results folder of Part 1's E3 run
```

**`code/analyze_p2e1.py`**

```diff
- REF = Path('<local path>')
+ REF = Path(os.environ.get('REF_DIR', 'REF_DIR_not_set'))   # results of the Qwen3.8-27B greedy VRB-100 run
```

**`code/analyze_p2e1.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'e3_quality'))
```

**`code/precheck_fn.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'e3_quality'))
```

Written for this repository (not part of the run): `code/tables.py` (recomputes every number from `data/`),
`code/run_vrb_public_p2.py` (runs the 40 public problems with the Part 2 block, including the Flash Next
prewarm), `figures/make_figures.py`, `scripts/recheck.sh`.
