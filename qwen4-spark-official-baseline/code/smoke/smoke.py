"""Plumbing smoke test before locking (public prompts only): start a config, /tokenize marker, 2 short requests."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 's0'))
import s0
from s0 import engines, sb, Monitor, load_prompts
name, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cfg = engines.load(s0.CONF / f'{name}.json')
short, longc = load_prompts()
blk = sb.SBBlock(cfg, out, 1, 'none', 1800, max_short=1024)
blk.mon = Monitor(out / 'monitor.csv', on_low_memory=lambda: engines.stop(cfg))
try:
    info = engines.start(cfg, out / 'server_start.log')
    print('ready', info['startup_s'], 's; mem', round(s0.mem_avail_gib(), 1), flush=True)
    kw = cfg['request_extra'].get('chat_template_kwargs', {})
    tok = s0.post(cfg, '/tokenize', {'model': cfg['model'], 'messages': short['M03']['messages'], 'add_generation_prompt': True, 'chat_template_kwargs': kw})
    txt = s0.post(cfg, '/detokenize', {'model': cfg['model'], 'tokens': tok['tokens']})['prompt']
    print('marker found', cfg['template_marker'] in txt, 'count', tok['count'], 'max_model_len', tok.get('max_model_len'), flush=True)
    n = s0.post(cfg, '/tokenize', {'model': cfg['model'], 'prompt': 'hello world ' * 100, 'add_special_tokens': False})['count']
    print('plain tokenize count', n, flush=True)
    r = blk.one(short['M03'], 'smoke', 1024, nonce=None, seed=1)
    print({k: r.get(k) for k in ('prompt_tokens', 'completion_tokens', 'finish', 't_first', 't_first_answer', 'tokens_at_first_answer', 'gen_tok_s', 'error')}, 'timeline', r['timeline'][:3], 'usage keys', sorted(r['usage']), flush=True)
    r2 = blk.one(short['M03'], 'smoke', None, nonce=None, seed=1)
    print('no max_tokens:', {k: r2.get(k) for k in ('completion_tokens', 'finish', 'error')}, 'timeline pts', len(r2['timeline']), flush=True)
finally:
    print(engines.stop(cfg, out / 'server.log'), 'guard', blk.mon.guard_fired)
    blk.mon.close()
