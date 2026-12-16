# Differences between the published code and the code as run

The code in this folder is the code that ran, copied unchanged except for the lines below. They replace:

- local paths, now environment variables (`VRB_DIR`, `HF_DIR`, `SB_CACHE_DIR`, `SECCOMP_PROFILE`, `P2_RUN_DIR`,
  `E3_DIR`, `Q27_RUN_DIR`) or paths to Part 1's folder next to this one (`../qwen4-spark-fp8-engines/code/`);
- the path of the lock-check script our run scripts called (`LOCKSH`; see PREREGISTRATION.md for what it checked);
- the names of three other local model servers that the run scripts waited for (`BLOCKERS_RE`).

Where a path became an environment variable, `import os` was added. Nothing else changed.

In the server configs (`code/configs/*.json`) the host side of each `-v` mount and the seccomp profile path were
written out; they are now `${HF_DIR}`, `${SB_CACHE_DIR}` and `${SECCOMP_PROFILE}`. Part 1's
`code/harness/engines.py` expands them when it starts a container. The model paths inside the container
(`/hf/hub/...`, `/hf/extra/...`) are as run; REPRODUCE.md says where to put each checkpoint.

The code imports Part 1's harness, E3 runner and analysis (`../qwen4-spark-fp8-engines/code/`). Their sha256
in this study's lock equal the sha256 in Part 1's locks, so they are the files Part 1 published (its own
differences are listed in its `code/AS_RUN_DIFFERENCES.md`).

**`code/make_configs.py`**

```diff
- CACHE = '<local path>'
+ CACHE = '${SB_CACHE_DIR}'
```

**`code/make_configs.py`**

```diff
- '-v', '<local path>:/hf:ro',
+ '-v', '${HF_DIR}:/hf:ro',
```

**`code/run_all.sh`**

```diff
- V=<local path>
+ V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}   # as run: a local path
```

**`code/run_all.sh`**

```diff
- LOCKSH=<our lock-check script>
+ LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
```

**`code/run_all.sh`**

```diff
- grep -q -E '^(<3 local servers>|q4-bench-server|sb-server)$'
+ grep -q -E "^(${BLOCKERS_RE:-q4-bench-server|sb-server})$"
```

**`code/lib/sb.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'qwen4-spark-fp8-engines' / 'code' / 'harness'))
```

**`code/s0/s0.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(ROOT.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'harness'))
```

**`code/s0/s0.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(ROOT.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'e1_compat' / 'day0'))
```

**`code/vrb/run_vrb.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(ROOT.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'e3_quality'))
```

**`code/vrb/analyze_vrb.py`**

```diff
- import math
- import random
+ import math
+ import os
+ import random
```

**`code/vrb/analyze_vrb.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'qwen4-spark-fp8-engines' / 'code' / 'e3_quality'))
```

**`code/vrb/analyze_vrb.py`**

```diff
- REF = Path('<local path>')
+ REF = Path(os.environ.get('P2_RUN_DIR', 'P2_RUN_DIR_not_set'))   # results folder of Part 2's run
```

**`code/smoke/smoke.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 's0'))
```

**`code/smoke/wtest.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 's0'))
```

**`code/addendum_fn/run_fn.sh`**

```diff
- V=<local path>
+ V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}   # as run: a local path
```

**`code/addendum_fn/run_fn.sh`**

```diff
- LOCKSH=<our lock-check script>
+ LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
```

**`code/addendum_fn/run_fn.sh`**

```diff
- grep -q -E '^(<3 local servers>|q4-bench-server|sb-server)$'
+ grep -q -E "^(${BLOCKERS_RE:-q4-bench-server|sb-server})$"
```

**`code/addendum_fn/run_fn_r2.sh`**

```diff
- V=<local path>
+ V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}   # as run: a local path
```

**`code/addendum_fn/run_fn_r2.sh`**

```diff
- LOCKSH=<our lock-check script>
+ LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
```

**`code/addendum_fn/run_fn_r2.sh`**

```diff
- grep -q -E '^(<3 local servers>|q4-bench-server|sb-server)$'
+ grep -q -E "^(${BLOCKERS_RE:-q4-bench-server|sb-server})$"
```

**`code/addendum_conc/run_conc.sh`**

```diff
- V=<local path>
+ V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}   # as run: a local path
```

**`code/addendum_conc/run_conc.sh`**

```diff
- LOCKSH=<our lock-check script>
+ LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
```

**`code/addendum_conc/run_conc.sh`**

```diff
- grep -q -E '^(<3 local servers>|q4-bench-server|sb-server)$'
+ grep -q -E "^(${BLOCKERS_RE:-q4-bench-server|sb-server})$"
```

**`code/addendum_conc/posthoc/kvsim.py`**

```diff
- import json
+ import json
+ import os
```

**`code/addendum_conc/posthoc/kvsim.py`**

```diff
- B = Path('<local path>')
+ B = Path(os.environ.get('Q27_RUN_DIR', 'Q27_RUN_DIR_not_set'))   # results folder of the 27B main run
```

**`code/addendum_q4/analyze_q4.py`**

```diff
- import sys
+ import os
+ import sys
```

**`code/addendum_q4/analyze_q4.py`**

```diff
- E3 = Path('<local path>')
+ E3 = Path(os.environ.get('E3_DIR', 'E3_DIR_not_set'))   # results folder of Part 1's E3 run
```

**`code/addendum_q4/make_configs_q4.py`**

```diff
- CACHE = '<local path>'
+ CACHE = '${SB_CACHE_DIR}'
```

**`code/addendum_q4/make_configs_q4.py`**

```diff
- PART1_CFG = Path('<local path>')
+ PART1_CFG = HERE.parents[2] / 'qwen4-spark-fp8-engines' / 'code' / 'harness' / 'configs' / 'q4fp8_vllm_mtp3.json'
```

**`code/addendum_q4/make_configs_q4.py`**

```diff
- '-v', '<local path>:/hf:ro',
+ '-v', '${HF_DIR}:/hf:ro',
```

**`code/addendum_q4/run_q4.sh`**

```diff
- V=<local path>
+ V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}   # as run: a local path
```

**`code/addendum_q4/run_q4.sh`**

```diff
- LOCKSH=<our lock-check script>
+ LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
```

**`code/addendum_q4/run_q4.sh`**

```diff
- grep -q -E '^(<3 local servers>|q4-bench-server|sb-server)$'
+ grep -q -E "^(${BLOCKERS_RE:-q4-bench-server|sb-server})$"
```

**`code/addendum_q4/run_smoke_q4.sh`**

```diff
- mkdir -p <local path>
+ mkdir -p ${SB_CACHE_DIR:?set SB_CACHE_DIR}/q4/
```

**`code/addendum_q4/run_smoke_q4.sh`**

```diff
- LOCKSH=<our lock-check script>
+ LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
```

**`code/addendum_q4/run_smoke_q4.sh`**

```diff
- grep -q -E '^(<3 local servers>|q4-bench-server|sb-server)$'
+ grep -q -E "^(${BLOCKERS_RE:-q4-bench-server|sb-server})$"
```

Written for this repository (not part of the run): `code/tables.py` (rebuilds the as-run summaries from
`data/`), `code/run_vrb_public_p3.py` (runs the 40 public problems with any of the configs),
`figures/make_figures.py`, `scripts/recheck.sh`.
