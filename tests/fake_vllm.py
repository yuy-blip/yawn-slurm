# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""A stand-in for `vllm serve` in tests. It behaves like the real one where that matters:

  python3 fake_vllm.py --uds PATH [STARTUP_S] [CHUNKS] [CHUNK_S] [DIE_S] [HANG_S] [LINGER_S] [--shutdown-timeout N]
                       [--max-num-seqs S] [--max-num-active-seqs A] [-dp D] [--scheduling-policy P] [--fake-kv E]
- DIE_S: (test) the server dies that many seconds after it is ready.
- HANG_S: (test) /v1/models and /health stop answering that many seconds after it is ready (a hung server).
- LINGER_S: (test) a stream's connection stays open that long after its last event ([DONE]).
- like vLLM, on SIGTERM it aborts running requests, or with --shutdown-timeout N lets them finish for up to N s.
- like vLLM, an API key (VLLM_API_KEY) guards only paths under /v1; /health and /invocations are open, and
  /invocations runs the same inference. A test that relies on the key alone must therefore fail.
- /v1/chat/completions (stream or not, with usage), /v1/completions, /v1/embeddings, /v1/models, /health, /invocations.
- like vLLM, `n` and `stream` are read leniently ("8" and 8.0 as 8, "false" as false: lenient()), and a request is
  run as one sequence per answer of `n` and per prompt or input of a list; at most S (the
  last --max-num-seqs, or the smaller --max-num-active-seqs, times -dp; 256 if not said) run at once, and fewer if
  the memory holds fewer (--fake-kv E, a test's stand-in for the KV cache). What waits is started in the order of
  (priority, arrival) with --scheduling-policy priority, else of arrival, and the head of that line blocks the rest.
  The priority is the X-Vllm-Priority header if it is a whole number, else the body's `priority`. Without priority
  scheduling, a priority other than 0 is refused with 400 (the strict form vLLM's documentation describes).
- like vLLM, a request whose connection closes is aborted: its sequences that wait leave the line, those running stop.
- like vLLM, a streamed answer gives each sequence's finish_reason in its own event (choices[i]) as it ends. A test may
  set how many steps each sequence takes (`fake_steps` in the body: a list, one a sequence).
- FAKE_VLLM_LOG: (test) a file to append what happens to each sequence (start, end, abort), one JSON object a line.
"""
import json
import os
import select
import signal
import socket
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler

a = sys.argv[1:]


def last(opt, default=None):  # like vLLM's argument parser: the last of an option counts ("--opt N" or "--opt=N")
    v = default
    for i, x in enumerate(a):
        if x == opt and i + 1 < len(a):
            v = a[i + 1]
        elif x.startswith(opt + "="):
            v = x.split("=", 1)[1]
    return v


UDS = a[a.index("--uds") + 1]
DRAIN = int(last("--shutdown-timeout", 0))
VALUED = ("--uds", "--shutdown-timeout", "--max-num-seqs", "--max-num-active-seqs", "-dp", "--scheduling-policy", "--fake-kv")
rest = [x for i, x in enumerate(a) if x not in VALUED and not x.startswith("-") and (i == 0 or a[i - 1] not in VALUED)]
STARTUP = float(rest[0]) if len(rest) > 0 else 2
CHUNKS = int(rest[1]) if len(rest) > 1 else 5
CHUNK_S = float(rest[2]) if len(rest) > 2 else 0.05
DIE_S = float(rest[3]) if len(rest) > 3 else 0
KEY = os.environ.get("VLLM_API_KEY")
HANG_S = float(rest[4]) if len(rest) > 4 else 0
LINGER_S = float(rest[5]) if len(rest) > 5 else 0
SEQS = int(last("--max-num-seqs", 256))
SEATS = min(SEQS, int(last("--max-num-active-seqs", SEQS))) * int(last("-dp", 1))
KV = int(last("--fake-kv", SEATS))  # how many the memory holds (a test's stand-in): the server admits no more
POLICY = last("--scheduling-policy", "fcfs")
LOG = os.environ.get("FAKE_VLLM_LOG")
ready_at = [0.0]
busy = [0]  # requests being answered
lock = threading.Lock()
draining = threading.Event()
line = threading.Condition()  # the scheduler: what waits, and how many run
waiting, running, arrival = [], [0], [0]


def note(**ev):
    if LOG:
        with open(LOG, "a") as f:
            f.write(json.dumps(dict(ev, t=time.time())) + "\n")


def admit(key, aborted):
    """Wait until this sequence is the head of the line and a place is free (vLLM: the head blocks the rest). -> False
    if its request was aborted meanwhile."""
    with line:
        me = [key]
        waiting.append(me)
        while True:
            if aborted.is_set():
                waiting.remove(me)
                line.notify_all()
                return False
            if min(waiting, key=lambda w: w[0]) is me and running[0] < min(SEATS, KV):
                waiting.remove(me)
                running[0] += 1
                line.notify_all()
                return True
            line.wait(0.05)


def release():
    with line:
        running[0] -= 1
        line.notify_all()


def lenient(value, kind):
    """A field as vLLM reads it (pydantic, not strict): an int from a whole float, a bool or a numeric text ("8", " 8 ",
    "8.0"); a bool from 0, 1 or a word ("false", "no", "off", "0", ...). -> the value, or raises ValueError."""
    if value is None:
        return None
    if kind is int:
        v = float(value.strip()) if isinstance(value, str) else value
        if isinstance(v, bool) or isinstance(v, (int, float)) and float(v).is_integer():
            return int(v)
        raise ValueError(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("0", "off", "f", "false", "n", "no", "1", "on", "t", "true", "y", "yes"):
        return value.strip().lower() in ("1", "on", "t", "true", "y", "yes")
    raise ValueError(value)


def parts(path, req):
    """How many sequences the request is (vLLM: one per answer of n, per prompt or input of a list)."""
    def count(x):
        return len(x) if isinstance(x, list) and x and all(isinstance(i, (str, list)) for i in x) else 1
    n = lenient(req.get("n"), int) or 1
    if path.endswith("/embeddings"):  # (vLLM 0.34: texts or token ids in input; or conversations in input or messages)
        return count(req.get("input") if req.get("input") is not None else req.get("messages"))
    if path.endswith("/completions") and not path.endswith("/chat/completions"):
        return n * count(req.get("prompt"))
    return n


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def address_string(self):
        return "client"

    def send_json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def guarded(self):
        return bool(KEY) and self.path.startswith("/v1") and self.headers.get("Authorization") != "Bearer " + KEY

    def do_GET(self):
        if self.guarded():
            return self.send_json(401, {"error": "Unauthorized"})
        if self.path in ("/health", "/v1/models") and HANG_S and time.time() > ready_at[0] + HANG_S:
            time.sleep(3600)
        if self.path == "/health":
            return self.send_json(200, {})
        return self.send_json(200, {"object": "list", "data": [{"id": "fake"}]})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.guarded():
            return self.send_json(401, {"error": "Unauthorized"})
        if draining.is_set():
            return self.send_json(503, {"error": "shutting down"})
        with lock:
            busy[0] += 1
        try:
            self.answer(raw)
        finally:
            with lock:
                busy[0] -= 1

    def watch(self, aborted, done):  # like vLLM: a request whose connection closes is aborted
        p = select.poll()
        p.register(self.connection, select.POLLIN | select.POLLHUP | select.POLLERR)
        while not done.is_set():
            if p.poll(100):
                try:
                    if self.connection.recv(1, socket.MSG_PEEK):
                        continue
                except OSError:
                    pass
                aborted.set()
                return

    def answer(self, raw):
        req = json.loads(raw or b"{}")
        head = self.headers.get("X-Vllm-Priority")
        try:
            prio = int(head) if head is not None else int(req.get("priority") or 0)
        except ValueError:
            prio = int(req.get("priority") or 0)
        if POLICY != "priority" and prio != 0:
            return self.send_json(400, {"error": {"message": "priority scheduling is not enabled", "code": 400}})
        msgs = req.get("messages") or [{}]
        tag = str(msgs[0].get("content") if isinstance(msgs[0], dict) else "") if "messages" in req else str(req.get("prompt", "emb"))[:40]
        try:
            k = parts(self.path, req)
            if not self.path.endswith("/embeddings"):  # (no such field there: vLLM leaves it alone)
                lenient(req.get("stream"), bool)
        except ValueError as e:
            return self.send_json(400, {"error": {"message": f"not a valid value: {e}", "code": 400}})
        lengths = [int(x) for x in req.get("fake_steps") or [] if isinstance(x, int)]
        prompt = len(json.dumps(req.get("messages", req.get("input", req.get("prompt", "")))))
        aborted, done = threading.Event(), threading.Event()
        threading.Thread(target=self.watch, args=(aborted, done), daemon=True).start()
        with line:
            arrival[0] += 1
            order = arrival[0]
        key = (prio if POLICY == "priority" else 0, order)
        stream = bool(lenient(req.get("stream"), bool)) and not self.path.endswith("/embeddings")  # (no stream field there)
        out_lock = threading.Lock()
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

        def ev(obj):
            data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
            with out_lock:
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

        def child(i):
            if not admit(key, aborted):
                note(ev="abort", tag=tag, child=i, prio=prio, waited=True)
                return
            note(ev="start", tag=tag, child=i, prio=prio)
            try:
                steps = 1 if self.path.endswith("/embeddings") else (lengths[i] if i < len(lengths) else CHUNKS)
                for _ in range(steps):
                    if aborted.is_set():
                        note(ev="abort", tag=tag, child=i, prio=prio, waited=False)
                        return
                    if stream:
                        try:
                            ev({"id": "x", "model": req.get("model"), "choices": [{"index": i, "delta": {"content": "hi "}}]})
                        except OSError:
                            aborted.set()
                            continue
                    time.sleep(CHUNK_S)
                if stream:
                    try:
                        ev({"id": "x", "model": req.get("model"), "choices": [{"index": i, "delta": {}, "finish_reason": "stop"}]})
                    except OSError:
                        aborted.set()
                note(ev="end", tag=tag, child=i, prio=prio)
            finally:
                release()

        ts = [threading.Thread(target=child, args=(i,), daemon=True) for i in range(k)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        done.set()
        if aborted.is_set():
            return
        if self.path.endswith("/embeddings"):
            return self.send_json(200, {"data": [{"embedding": [0.0] * 4, "index": i} for i in range(k)],
                                        "usage": {"prompt_tokens": prompt, "total_tokens": prompt}, "seen_priority": prio})
        if not stream:
            return self.send_json(200, {"id": "x", "model": req.get("model"), "seen_cache_salt": req.get("cache_salt"),
                                        "seen_path": self.path, "seen_priority": prio, "seen_priority_header": head,
                                        "choices": [{"index": i, "message": {"role": "assistant", "content": "hi " * CHUNKS}}
                                                    for i in range(k)],
                                        "usage": {"prompt_tokens": prompt, "completion_tokens": CHUNKS * k,
                                                  "total_tokens": prompt + CHUNKS * k}})
        try:
            if (req.get("stream_options") or {}).get("include_usage"):
                ev({"id": "x", "model": req.get("model"), "choices": [],
                    "usage": {"prompt_tokens": prompt, "completion_tokens": CHUNKS * k, "total_tokens": prompt + CHUNKS * k}})
            ev(b"[DONE]")
            time.sleep(LINGER_S)
            self.wfile.write(b"0\r\n\r\n")
        except OSError:
            pass


class Unix(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def on_term(*_):
    draining.set()
    end = time.time() + DRAIN
    while busy[0] and time.time() < end:
        time.sleep(0.05)
    os._exit(0)


signal.signal(signal.SIGTERM, on_term)
time.sleep(STARTUP)
srv = Unix(UDS, H)
ready_at[0] = time.time()
if DIE_S:
    threading.Timer(DIE_S, lambda: os._exit(1)).start()
srv.serve_forever()
