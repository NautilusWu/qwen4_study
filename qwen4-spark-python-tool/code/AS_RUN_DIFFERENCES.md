# Differences between the published code and the code as run

The files under `speed_research/` are the code that ran, copied unchanged except for the lines below: local paths, now the environment variable `STUDY_ROOT` (a folder with `optimized_inference/`, `b2_opt/`
and `speed_research/`, laid out like Part 4's `code/`) and `VRB_DIR` (VRB-100 v1.0.0), and the path of the lock-check script our run scripts called (`LOCKSH`).

The run scripts import the server and client code of Part 4 (`../../qwen4-spark-optimized-inference/code/`). They need the whole VRB-100 with its private problems, recorded dialogs and lock files,
which are not published. They are here so that the exact procedure can be read. `check_run.py`, `check_setups.py` and `check_invalid.py` read the dialogs; `run_all.sh` calls the scripts in order.
Comments and printed text are as they ran.

**`speed_research/pipeline_2026-12-27/pipe.py`**

```diff
- cwd='<local path>'
+ cwd=os.environ['VRB_DIR']
```

**`speed_research/pipeline_2026-12-27/pipe.py`**

```diff
- Path('<local path>')
+ Path(__import__('os').environ.get('STUDY_ROOT', 'STUDY_ROOT_not_set'))
```

**`speed_research/pipeline_2026-12-27/analyze_tools.py`**

```diff
- Path('<local path>')
+ Path(__import__('os').environ.get('STUDY_ROOT', 'STUDY_ROOT_not_set'))
```

**`speed_research/tools100/analyze.py`**

```diff
- Path('<local path>')
+ Path(__import__('os').environ.get('STUDY_ROOT', 'STUDY_ROOT_not_set'))
```

**`speed_research/tools100/run_all.sh`**

```diff
- L=<local path>
+ L=${LOCKSH:?set LOCKSH to a lock-check script}
```

**`speed_research/tools_setups/analyze_setups.py`**

```diff
- Path('<local path>')
+ Path(__import__('os').environ.get('STUDY_ROOT', 'STUDY_ROOT_not_set'))
```

**`speed_research/tools_setups/run_all.sh`**

```diff
- Q=<local path>
+ Q=${STUDY_ROOT:?set STUDY_ROOT to the folder with optimized_inference/, b2_opt/ and speed_research/}
```

**`speed_research/tools_setups/check_speed.py`**

```diff
- '<local path>'
+ str(__import__('pathlib').Path(__file__).resolve().parent / 'results')
```

Written for this repository (not part of the runs): `tables.py`, `extra_numbers.py`, `run_vrb_public_tool.py`, `../figures/make_figures.py`, `../scripts/recheck.sh`, `../sandbox/Dockerfile`.
