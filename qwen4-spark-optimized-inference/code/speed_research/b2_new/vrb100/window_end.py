"""KB-022: one request to the very end of the 262,144 window with the new version, before the formal run. Phase 3's own check (p3/window_end_check.py,
unchanged; public prompt, ignore_eos, 253,984 + 8,160 tokens), with the new version's server command.   python3 -u window_end.py     counts only"""
import json
import sys

import run_vrb as v  # noqa: F401  (switches the server command)
import window_end_check as w

w.OUT = v.HERE / 'window_end'
w.OUT.mkdir()
w.servers.use_container_urls()
res = w.check('b2')
(w.OUT / 'result.json').write_text(json.dumps(res, indent=1))
print(json.dumps({k: x for k, x in res.items() if k != 'egress'}))
print('WINDOW-END', 'PASS' if res['pass'] else 'FAIL', flush=True)
sys.exit(not res['pass'])
