"""Pre-relock test of s0.build_w on a real server (tokenize only, no generation). Public prompts only."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 's0'))
import s0
name, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
cfg = s0.engines.load(s0.CONF / f'{name}.json')
short, longc = s0.load_prompts()
try:
    info = s0.engines.start(cfg, out / 'server_start.log'); print('ready', info['startup_s'], flush=True)
    kw = cfg['request_extra'].get('chat_template_kwargs', {})
    wrow, build = s0.build_w(cfg, kw, short, longc)
    print('BUILD', json.dumps(build), flush=True)
finally:
    print(s0.engines.stop(cfg, out / 'server.log'), flush=True)
