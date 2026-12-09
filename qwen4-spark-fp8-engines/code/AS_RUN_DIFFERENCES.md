# Differences between the published code and the code as run

The code here is the code that ran, copied unchanged except for the lines below. They replace local paths
(set them with environment variables) and the names of three local model servers the harness refused to run
next to (set `BLOCKERS`, space-separated container names, if you want the same check).

In every config (`code/*/configs/*.json`) the host side of each `-v` mount was written out; it is now
`${HF_DIR}` (Hugging Face cache, with `hub/` inside), `${CACHE_DIR}` (engine caches) or `${TF_CACHE_DIR}`
(TensorFold kernel cache, reference row only). `code/harness/engines.py` expands them when it starts a container.

**`code/harness/engines.py`**

```diff
- import json
- import subprocess
+ import json
+ import os
+ import subprocess
```

**`code/harness/engines.py`**

```diff
- BLOCKERS = (<three local container names>)
+ BLOCKERS = tuple(os.environ.get('BLOCKERS', '').split())   # as run: the names of three local model servers
```

**`code/harness/engines.py`**

```diff
- argv = ['docker', 'run', '-d', '--name', cfg['container'], *cfg['docker_args'], cfg['image'], *cfg['cmd']]
+ argv = ['docker', 'run', '-d', '--name', cfg['container'], *map(os.path.expandvars, cfg['docker_args']),
+             cfg['image'], *cfg['cmd']]   # as run: host paths written out in docker_args
```

**`code/harness/run_block.py`**

```diff
- PROMPTS = HERE.parent / 'parts' / 'part01_fp8_engines' / 'prompts'
+ PROMPTS = HERE.parent.parent / 'prompts'
```

**`code/e1_compat/day0/e1_day0.py`**

```diff
- import urllib.request
- from pathlib import Path
+ import os
+ import urllib.request
+ from pathlib import Path
```

**`code/e1_compat/day0/e1_day0.py`**

```diff
- HARNESS = Path('<local path>')
+ HARNESS = Path(__file__).resolve().parent.parent.parent / 'harness'
```

**`code/e1_compat/day0/e1_day0.py`**

```diff
- P1 = HARNESS.parent / 'parts' / 'part01_fp8_engines'
+ P1 = HARNESS.parent.parent
```

**`code/e1_compat/day0/e1_day0.py`**

```diff
- EX = Path('<local path>')
+ EX = Path(os.environ.get('PART4_EXAMPLES', 'PART4_EXAMPLES_not_set'))
```

**`code/e1_compat/day0/analyze_day0.py`**

```diff
- HARNESS = Path('<local path>')
+ HARNESS = Path(__file__).resolve().parent.parent.parent / 'harness'
```

**`code/e1_compat/day0/analyze_day0.py`**

```diff
- P1 = HARNESS.parent / 'parts' / 'part01_fp8_engines'
+ P1 = HARNESS.parent.parent
```

**`code/e1_compat/day0/analyze_day0.py`**

```diff
- EX = Path('<local path>')
+ EX = Path(os.environ.get('PART4_EXAMPLES', 'PART4_EXAMPLES_not_set'))
```

**`code/e2_speed/make_configs.py`**

```diff
- HC = Path('<local path>')
+ HC = Path(__file__).resolve().parent.parent / 'harness' / 'configs'
```

**`code/e2_speed/e2_block.py`**

```diff
- HARNESS = Path('<local path>')
+ HARNESS = Path(__file__).resolve().parent.parent / 'harness'
```

**`code/e2_speed/analyze_e2.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'harness'))
```

**`code/e2_speed/posthoc_e2.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'harness'))
```

**`code/e3_quality/run_e3.py`**

```diff
- import argparse
- import json
+ import argparse
+ import json
+ import os
```

**`code/e3_quality/run_e3.py`**

```diff
- HARNESS = Path('<local path>')
+ HARNESS = Path(__file__).resolve().parent.parent / 'harness'
```

**`code/e3_quality/run_e3.py`**

```diff
- VRB = Path('<local path>')
+ VRB = Path(os.environ.get('VRB_DIR', 'VRB_DIR_not_set'))   # the full VRB-100 v1.0.0 folder (private parts included)
```

**`code/e3_quality/analyze_e3.py`**

```diff
- import math
- import random
+ import math
+ import os
+ import random
```

**`code/e3_quality/analyze_e3.py`**

```diff
- sys.path.insert(0, '<local path>')
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'harness'))
+ sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'e2_speed'))
```

**`code/e3_quality/analyze_e3.py`**

```diff
- sys.path.insert(0, '<local path>')
+ sys.path.insert(0, os.environ.get('PART7_CODE', 'PART7_CODE_not_set'))   # Qwen3.8 series Part 7 code/
```

**`code/e3_quality/analyze_e3.py`**

```diff
- REF = Path('<local path>')
+ REF = Path(os.environ.get('REF_DIR', 'REF_DIR_not_set'))   # results of the Qwen3.8-27B VRB-100 run
```

**`prompts/README.md`**

One section was removed for publication. The prompt files and the scripts that built and checked them are byte-identical to the locked ones (hashes in `prompts/README.md` and `PREREGISTRATION.md`).
