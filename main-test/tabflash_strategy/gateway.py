"""Loopback-only OpenAI-shaped endpoint backed by isolated single-GPU workers."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def worker(conn, gpu, cfg, logfile):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import contextlib
    with open(logfile, 'a', encoding='utf-8', buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            from backend import Backend
            backend = Backend(cfg)
            conn.send(('ready', None))
            while True:
                body = conn.recv()
                if body is None:
                    return
                try:
                    result = backend(body)
                    result['tabflash']['gpu'] = gpu
                    conn.send(('ok', result))
                except Exception as exc:
                    traceback.print_exc()
                    conn.send(('error', f'{type(exc).__name__}: {exc}'))
        except BaseException as exc:
            traceback.print_exc()
            try:
                conn.send(('fatal', f'{type(exc).__name__}: {exc}'))
            except (BrokenPipeError, EOFError, OSError):
                pass
        finally:
            conn.close()


class Pool:
    def __init__(self, gpus, cfg, logs, factory=worker):
        self.slots, self.available = [], queue.Queue()
        self.closed = False
        ctx = mp.get_context('spawn')
        Path(logs).mkdir(parents=True, exist_ok=True)
        try:
            for gpu in gpus:
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=factory, args=(child, gpu, cfg, str(Path(logs) / f'gpu_{gpu}.log')))
                proc.start()
                child.close()
                self.slots.append((parent, proc))
            for i, (conn, proc) in enumerate(self.slots):
                kind, message = self.receive(conn, proc, 900)
                if kind != 'ready':
                    raise RuntimeError(message)
                print(f'Model ready on GPU {gpus[i]}', flush=True)
                self.available.put(i)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def receive(conn, proc, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if conn.poll(0.2):
                return conn.recv()
            if not proc.is_alive():
                raise RuntimeError('Model worker exited; see GPU log')
        raise TimeoutError('Model request/load deadline exceeded')

    def call(self, body):
        deadline = time.monotonic() + 6900
        while not self.closed:
            try:
                idx = self.available.get(timeout=0.2)
                break
            except queue.Empty:
                if not any(p.is_alive() for _, p in self.slots):
                    raise RuntimeError('All model workers exited')
                if time.monotonic() > deadline:
                    raise TimeoutError('Model queue deadline exceeded')
        else:
            raise RuntimeError('Pool closed')
        conn, proc = self.slots[idx]
        reusable = True
        try:
            conn.send(body)
            kind, result = self.receive(conn, proc, max(1, deadline - time.monotonic()))
            if kind != 'ok':
                raise ValueError(result)
            return result
        except (EOFError, OSError, TimeoutError, RuntimeError):
            reusable = False
            if proc.is_alive():
                proc.terminate()
            raise
        finally:
            if reusable and not self.closed:
                self.available.put(idx)

    def close(self):
        self.closed = True
        for conn, proc in self.slots:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=10)
            if proc.is_alive():
                proc.kill()
                proc.join()
            conn.close()


def serve(pool, port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != '/v1/chat/completions':
                self.send_error(404)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 100_000_000:
                    raise ValueError('Invalid request length')
                body = json.loads(self.rfile.read(length))
                result, code = pool.call(body), 200
            except Exception as exc:
                result, code = {'error': {'message': f'{type(exc).__name__}: {exc}'}}, 400
            raw = json.dumps(result, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
