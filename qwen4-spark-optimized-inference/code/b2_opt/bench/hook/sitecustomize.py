"""Replay runs only (both arms, PYTHONPATH=/hook, B2OPT_REPLAY=1, server flag --enable-trace-replay): a request whose seed has a
file /trace/<seed>.json gets that token list as SamplingParams.trace_decode_token_ids. vLLM's own trace replay does the rest:
the model, the drafter and the sampler run as always, then the token drawn is replaced by the recorded one and a draft counts
as accepted if it equals the recorded token. The API does not expose the parameter, hence this file."""
import importlib.abc
import importlib.util
import json
import os
import sys
import types


def p_trace(mod):
    cls = mod.TraceReplayState
    orig = cls.add_request

    def add_request(self, req_idx, sampling_params):
        f = f'/trace/{sampling_params.seed}.json'
        if sampling_params.seed is not None and os.path.exists(f):
            sampling_params = types.SimpleNamespace(trace_decode_token_ids=json.load(open(f)))
        return orig(self, req_idx, sampling_params)
    cls.add_request = add_request


PATCH = {'vllm.v1.worker.gpu.sample.trace_replay': p_trace} if os.environ.get('B2OPT_REPLAY') == '1' else {}


class Finder(importlib.abc.MetaPathFinder):
    busy = set()

    def find_spec(self, name, path=None, target=None):
        if name not in PATCH or name in self.busy:
            return None
        self.busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy.discard(name)
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            PATCH[name](module)
            sys.stderr.write(f'B2OPT-REPLAY patched {name} in pid {os.getpid()}\n')
        spec.loader.exec_module = exec_module
        return spec


if PATCH:
    sys.meta_path.insert(0, Finder())
