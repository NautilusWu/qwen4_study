# Differences between the published code and the code as run

The files under `optimized_inference/`, `b2_opt/` and `speed_research/` are the code that ran, copied unchanged except for the lines below. The three folders keep the
layout of our working folder, so the scripts find each other. The replacements:

- local paths, now paths relative to the file, to this repository's Part 1 and Part 3 folders, or environment variables: `HF_DIR`, `SB_CACHE_DIR`, `VRB_DIR`, `A3_DIR`
  (results folder of Part 3's Qwen4 run), `B2OPT_RECIPE`;
- the path of the lock-check script our run scripts called (`LOCKSH`);
- a check for one other local model server, removed;
- a few words in comments of `speed_research/b2_new/head_check.py` and `speed_research/b2_new/vrb100/run_vrb.py`.

Comments and printed text in the later scripts are partly in Chinese, as they ran. Not published: the VRB-100 dev and holdout problems, every reply, the recorded texts
(`private/`), and the lock scripts. The scripts that need them are here to be read; REPRODUCE.md says what runs from this repository alone.

**`optimized_inference/p2/servers.py`**

```diff
- import json
- import shlex
+ import json
+ import os
+ import shlex
```

**`optimized_inference/p2/servers.py`**

```diff
- HUB = Path.home() / '<local path>'
+ HUB = Path(os.environ.get('HF_DIR', 'HF_DIR_not_set')) / 'extra/hub'
```

**`optimized_inference/p2/servers.py`**

```diff
-     args = list(c['docker_args'])
+     args = [os.path.expandvars(x) for x in c['docker_args']]   # the config has ${HF_DIR}, ${SB_CACHE_DIR}
```

**`optimized_inference/p2/client4.py`**

```diff
- '<local path>'
+ str(__import__('pathlib').Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/lib')
```

**`optimized_inference/p2/checks.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/s0')
```

**`optimized_inference/p2/checks.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/e3_quality')
```

**`optimized_inference/p2/checks.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/e3_quality')
```

**`optimized_inference/p2/run_phase2.sh`**

```diff
- L=<local path>
+ L=${LOCKSH:?set LOCKSH to a lock-check script}
```

**`optimized_inference/p3/run_p4.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/s0')
```

**`optimized_inference/p3/run_p4.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/e3_quality')
```

**`optimized_inference/p3/run_all.sh`**

```diff
- L=<local path>
+ L=${LOCKSH:?set LOCKSH to a lock-check script}
```

**`optimized_inference/p3/score_p4.sh`**

```diff
- V=<local path>
+ V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}
```

**`optimized_inference/p3/analyze_p4.py`**

```diff
- Path('<local path>')
+ Path(__import__('os').environ.get('A3_DIR', 'A3_DIR_not_set'))
```

**`optimized_inference/p3/analyze_p4.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/vrb')
```

**`optimized_inference/p3/analyze_p4.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/e3_quality')
```

**`optimized_inference/p3/window_end_check.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/s0')
```

**`optimized_inference/configs/b0_new.json`**

```diff
- <local path>:/hf:ro
+ ${HF_DIR}:/hf:ro
```

**`optimized_inference/configs/b0_new.json`** (4 times)

```diff
- <local path>
+ ${SB_CACHE_DIR}
```

**`optimized_inference/configs/b0_old.json`**

```diff
- <local path>:/hf:ro
+ ${HF_DIR}:/hf:ro
```

**`optimized_inference/configs/b0_old.json`** (4 times)

```diff
- <local path>
+ ${SB_CACHE_DIR}
```

**`optimized_inference/configs/make_configs_b0.py`**

```diff
- Path('<local path>')
+ Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/configs/q4_fp8_nightly_l1.json'
```

**`optimized_inference/r0/r0.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/s0')
```

**`optimized_inference/r0/run_r0.sh`**

```diff
- bash <local path>
+ bash ${LOCKSH:?set LOCKSH to a lock-check script}
```

**`optimized_inference/r1/run_r1.py`**

```diff
- hf = Path.home() / '<local path>'
+ hf = Path(__import__('os').environ['HF_DIR']) / 'extra'
```

**`optimized_inference/r1/run_r1.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/harness')
```

**`optimized_inference/r2/run_r2.py`**

```diff
- HUB = Path.home() / '<local path>'
+ HUB = Path(__import__('os').environ.get('HF_DIR', 'HF_DIR_not_set')) / 'extra/hub'
```

**`optimized_inference/r2/run_r2.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/harness')
```

**`optimized_inference/r3/run_r3.py`**

```diff
- HF = Path.home() / '<local path>'
+ HF = Path(__import__('os').environ.get('HF_DIR', 'HF_DIR_not_set')) / 'extra'
```

**`optimized_inference/r3/run_r3.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/harness')
```

**`optimized_inference/dist_test/run_dist.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/harness')
```

**`b2_opt/bench/run_b2opt.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[2] / 'speed_research/b2_profile')
```

**`b2_opt/bench/build_work.py`**

```diff
- '<local path>:/hf:ro'
+ __import__('os').environ['HF_DIR'] + '/extra:/hf:ro'
```

**`b2_opt/bench/build_work.py`**

```diff
- '<local path>:/prof:ro'
+ str(Path(__file__).resolve().parents[2] / 'speed_research/b2_profile') + ':/prof:ro'
```

**`b2_opt/bench/build_work.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/e3_quality')
```

**`b2_opt/bench/build_work.py`**

```diff
- Path('<local path>')
+ Path(__file__).resolve().parents[2] / 'optimized_inference'
```

**`b2_opt/bench/baseline_reconcile.py`**

```diff
- Path('<local path>')
+ Path(__file__).resolve().parents[2] / 'optimized_inference'
```

**`b2_opt/bench/baseline_reconcile.py`**

```diff
- Path('<local path>')
+ Path(__file__).resolve().parents[2] / 'speed_research/ops_next/small_tests/results/srv'
```

**`b2_opt/vrb100/run_vrb.py`**

```diff
- Path('<local path>')
+ Path(__file__).resolve().parents[2] / 'optimized_inference'
```

**`b2_opt/vrb100/analyze.py`**

```diff
- Path('<local path>')
+ Path(__file__).resolve().parents[2] / 'optimized_inference'
```

**`b2_opt/vrb100/score.sh`**

```diff
- V=<local path>
+ V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}
```

**`speed_research/b2_profile/common.py`**

```diff
- \
-         and not servers.sh(['docker', 'ps', '-q', '-f', 'name=<another local server>']).stdout.strip()
```

**`speed_research/b2_profile/common.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/harness')
```

**`speed_research/b2_profile/common.py`**

```diff
- Path('<local path>')
+ Path(__file__).resolve().parents[2] / 'optimized_inference'
```

**`speed_research/drafter_ft/collect.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[2] / 'b2_opt/bench')
```

**`speed_research/b2_new/run_new.py`**

```diff
- '<local path>'
+ str(Path(__file__).resolve().parents[2] / 'b2_opt/bench')
```

**`speed_research/b2_new/gpu.sh`**

```diff
- R=<local path>
+ R=${B2OPT_RECIPE:?set B2OPT_RECIPE to a patched clone (recipes/b2-opt)}
```

**`speed_research/b2_new/gpu.sh`**

```diff
- <local path>:/hf:ro
+ ${HF_DIR:?}/extra:/hf:ro
```

**`speed_research/b2_new/gpu.sh`**

```diff
- [ -z "$(docker ps -q -f name=<another local server>)" ] || { echo "<another local server> is running"; exit 1; }
```

**`speed_research/b2_new/vrb100/run_vrb.py`**

```diff
- Path('<local path>')
+ Path(__file__).resolve().parents[3] / 'optimized_inference'
```

**`speed_research/b2_new/vrb100/analyze.py`**

```diff
- Path('<local path>')
+ Path(__file__).resolve().parents[3] / 'b2_opt/vrb100'
```

**`speed_research/b2_new/vrb100/run_all.sh`**

```diff
- Q=<local path>
+ Q=$(cd "$PWD" && while [ ! -d optimized_inference ]; do cd ..; done && pwd)   # as run: a local path; this repository's code/ folder
```

**`speed_research/b2_new/vrb100/score.sh`**

```diff
- V=<local path>
+ V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}
```

**`speed_research/b2_new/vrb100/score.sh`**

```diff
- M=<local path>
+ M=$PWD/../../../optimized_inference/p3/merge_resume.py
```

**`speed_research/b2_new/vrb100/recheck.py`**

```diff
- Q = '<local path>'
+ Q = str(__import__('pathlib').Path(__file__).resolve().parents[3]) + '/'
```

**`speed_research/b2_new/vrb100_s2/run_all.sh`**

```diff
- Q=<local path>
+ Q=$(cd "$PWD" && while [ ! -d optimized_inference ]; do cd ..; done && pwd)   # as run: a local path; this repository's code/ folder
```

**`speed_research/b2_new/vrb100_s2/score.sh`**

```diff
- V=<local path>
+ V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}
```

**`speed_research/b2_new/vrb100_s2/score.sh`**

```diff
- M=<local path>
+ M=$PWD/../../../optimized_inference/p3/merge_resume.py
```

Written for this repository (not part of the runs): `tables.py`, `run_vrb_public_p4.py`, `../figures/make_figures.py`, `../scripts/recheck.sh`.
