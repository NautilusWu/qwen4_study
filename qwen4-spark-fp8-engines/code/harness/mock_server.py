"""A fake OpenAI-compatible streaming server with a known speed, to test the harness without a GPU.

Each request: a role-only chunk at once (must not count as the first token), the first token after `ttft` seconds,
then the remaining tokens in bursts of `burst` tokens every burst/rate seconds (the shape multi-token prediction gives),
so the true generation speed after the first token is exactly `rate`. Thinking first, then the answer; with `tools`
in the request, the answer is a tool call streamed in fragments. Usage comes in a last chunk.
Per-request overrides (test only): mock_n, mock_rate, mock_burst, mock_ttft, mock_error.

  python3 mock_server.py --port 8199 --n 200 --rate 500 --burst 3 --ttft 0.05
"""
import argparse
import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CFG = {'n': 200, 'rate': 500.0, 'burst': 3, 'ttft': 0.05}
TOOL_ARGS = '{"city": "Lisbon", "unit": "celsius"}'


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == '/health':
            return self._json(200, {'ok': True})
        if self.path == '/v1/models':
            return self._json(200, {'data': [{'id': 'mock'}]})
        return self._json(404, {})

    def _chunk(self, obj):
        data = b'data: ' + json.dumps(obj).encode() + b'\n\n'
        self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n')
        self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if body.get('mock_error'):
            return self._json(500, {'error': 'mock failure'})
        n = int(body.get('mock_n', CFG['n']))
        rate = float(body.get('mock_rate', CFG['rate']))
        burst = int(body.get('mock_burst', CFG['burst']))
        ttft = float(body.get('mock_ttft', CFG['ttft']))
        max_tokens = int(body.get('max_tokens', 10**9))
        finish = 'stop'
        if n > max_tokens:
            n, finish = max_tokens, 'length'
        tools = bool(body.get('tools'))
        self._named = False
        prompt_chars = sum(len(m.get('content') or '') for m in body.get('messages', []))
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()
        t0 = time.perf_counter()
        base = {'id': 'x', 'object': 'chat.completion.chunk', 'model': 'mock'}
        self._chunk({**base, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]})
        # token k (0-based) is sent at ttft for k = 0, then at ttft + ceil(k / burst) * burst / rate
        sizes = [1] + [burst] * ((n - 1) // burst) + ([(n - 1) % burst] if (n - 1) % burst else [])
        # tool mode: the chunks of the second half carry the call (name first, then the arguments, padded with
        # JSON whitespace so that every chunk carries text, as every token of a real engine does)
        tool_chunks, acc = 0, 0
        for size in sizes:
            tool_chunks += acc + size > n // 2
            acc += size
        pieces = max(tool_chunks - 1, 1)
        args = TOOL_ARGS.ljust(pieces)
        step = math.ceil(len(args) / pieces)
        self._frags = [args[i:i + step] for i in range(0, len(args), step)]
        try:
            self._stream(sizes, n, rate, ttft, t0, base, tools, finish, prompt_chars)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _stream(self, sizes, n, rate, ttft, t0, base, tools, finish, prompt_chars):
        sent = 0
        for j, size in enumerate(sizes):
            when = ttft + (0 if j == 0 else (sent - 1 + size) / rate)
            delay = t0 + when - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            if tools and sent + size > n // 2:
                delta = self._tool_delta()
            elif sent + size > n // 2:
                delta = {'content': 'a ' * size}
            else:
                delta = {'reasoning_content': 't ' * size}
            self._chunk({**base, 'choices': [{'index': 0, 'delta': delta}]})
            sent += size
        self._chunk({**base, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls' if tools else finish}]})
        self._chunk({**base, 'choices': [], 'usage': {'prompt_tokens': prompt_chars // 4, 'completion_tokens': n,
                                                      'total_tokens': prompt_chars // 4 + n}})
        data = b'data: [DONE]\n\n'
        self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n0\r\n\r\n')
        self.wfile.flush()

    def _tool_delta(self):
        """Tool-call fragments: the first one carries the name, the rest split the (padded) arguments."""
        if not self._named:
            self._named = True
            return {'tool_calls': [{'index': 0, 'id': 'call_0', 'type': 'function',
                                    'function': {'name': 'get_weather', 'arguments': ''}}]}
        frag = self._frags.pop(0) if self._frags else ' '
        return {'tool_calls': [{'index': 0, 'function': {'arguments': frag}}]}


def serve(port, **cfg):
    CFG.update({k: v for k, v in cfg.items() if v is not None})
    srv = ThreadingHTTPServer(('127.0.0.1', port), H)
    srv.daemon_threads = True
    return srv


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8199)
    ap.add_argument('--n', type=int)
    ap.add_argument('--rate', type=float)
    ap.add_argument('--burst', type=int)
    ap.add_argument('--ttft', type=float)
    a = ap.parse_args()
    serve(a.port, n=a.n, rate=a.rate, burst=a.burst, ttft=a.ttft).serve_forever()
