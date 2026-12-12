# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""yawn_slurm.worker: runs inside the Slurm job. Starts the model server, passes on to it only the gateway's requests,
and tells the gateway where it is.

  python3 -m yawn_slurm.worker -- vllm serve MODEL --uds {socket}

In the server command, `{socket}` is replaced by the path of a Unix socket in a directory only this account can open
(vLLM: --uds). A server on a TCP port could be used by other jobs on the node without the gateway, so there is no
such form.

- The worker listens on the node's network and passes a request on only if it carries this job's secret, whatever
  the path. The model server itself is never on the network, so its own unguarded paths cannot be used.
- Once the server answers /v1/models, the worker registers with the gateway (YAWN_GATEWAY) using YAWN_TOKEN and
  repeats that every few seconds. The gateway learns the address from the connection itself.
- SIGTERM (cancel, preemption, time limit): tell the gateway (so it answers new requests at once, with the reason),
  then let the server finish the requests it has, for as long as its --shutdown-timeout says.
- A shared job also tells the gateway how many sequences its server runs at once (--max-num-seqs, or the smaller
  --max-num-active-seqs, times its data-parallel size): the gateway sends it no more than that, and orders what waits
  in it by a number (vLLM: --scheduling-policy priority). Without both, it says so before it starts the server, and ends.
- When the gateway closes a request's connection (its client left), the worker closes the server's: vLLM then stops
  that request.
- A user's own job (started with llm-up) is like any other job of theirs: it ends at its time limit or when they
  cancel it, never because it sat idle.
Environment, set by the gateway or by llm-up: YAWN_GATEWAY, YAWN_TOKEN, YAWN_MODEL, YAWN_BEAT_S (a quarter of the
gateway's beat_ttl_s); by Slurm: SLURM_JOB_ID.
"""
import hmac
import json
import os
import secrets
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from yawn_slurm.common import option_pairs, server_says

DROP = {"authorization", "connection", "keep-alive", "host", "te", "upgrade", "proxy-authorization"}


def say(*a):
    print(time.strftime("[%F %T]"), *a, flush=True)


def connect(upstream, timeout):
    """A socket to the model server's Unix socket."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(upstream[1])
    return s


def answers(upstream, path, timeout):
    """Does the model server answer `path` with 200 within `timeout` seconds?"""
    try:
        s = connect(upstream, timeout)
        try:
            s.sendall(f"GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode())
            head = s.recv(64)
        finally:
            s.close()
        return head.split(b" ", 2)[1:2] == [b"200"]
    except OSError:
        return False


def make_handler(upstream, secret):
    want = ("Bearer " + secret).encode()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        timeout = 60

        def log_message(self, fmt, *a):
            pass

        def refuse(self, code, text):
            body = json.dumps({"error": text}).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

        def relay(self):
            self.close_connection = True
            if not hmac.compare_digest((self.headers.get("Authorization") or "").encode(), want):
                return self.refuse(401, "Unauthorized")  # every path, not only the ones the server itself guards
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n > 0 else b""
            except (ValueError, OSError):
                return self.refuse(400, "Bad request")
            head = [f"{self.command} {self.path} HTTP/1.1", "Host: localhost", "Connection: close"]
            head += [f"{k}: {v}" for k, v in self.headers.items() if k.lower() not in DROP]
            try:
                up = connect(upstream, 30)
            except OSError:
                return self.refuse(502, "The model server is not answering")
            sent = False
            try:
                up.settimeout(None)  # the gateway decides how long an answer may take
                up.sendall(("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + body)
                p = select.poll()  # both sides: the gateway sends nothing more, so its side readable means it closed
                p.register(up, select.POLLIN | select.POLLHUP | select.POLLERR)
                p.register(self.connection, select.POLLIN | select.POLLHUP | select.POLLERR)
                while True:
                    ready = dict(p.poll())
                    if self.connection.fileno() in ready and not self.connection.recv(1, socket.MSG_PEEK):
                        break  # the gateway closed (its client left): closing `up` stops the server's work
                    if up.fileno() not in ready:
                        continue
                    chunk = up.recv(65536)
                    if not chunk:
                        break
                    self.connection.sendall(chunk)  # if the gateway hung up this raises, and closing `up` stops the server's work
                    sent = True
            except OSError:
                if not sent:
                    self.refuse(502, "The model server is not answering")
            finally:
                up.close()

        do_POST = relay

    return H


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit(__doc__)
    i = argv.index("--")
    if argv[:i]:
        sys.exit(__doc__)
    cmd = argv[i + 1:]
    try:
        gw_url, model = os.environ["YAWN_GATEWAY"].rstrip("/"), os.environ["YAWN_MODEL"]
        token, beat, job = os.environ["YAWN_TOKEN"], os.environ["YAWN_BEAT_S"], os.environ["SLURM_JOB_ID"]
    except KeyError as e:
        sys.exit(f"yawn_slurm.worker: {e.args[0]} is not set (the job must be submitted by the gateway or by llm-up)")
    try:
        beat_s = float(beat)
    except ValueError:
        beat_s = 0
    if not beat_s > 0:
        sys.exit("yawn_slurm.worker: YAWN_BEAT_S must be a number above 0")
    secret = secrets.token_hex(16)

    tmp = tempfile.mkdtemp(prefix="yawn-")  # mode 0700
    if not any("{socket}" in c for c in cmd):
        sys.exit("yawn_slurm.worker: the server command needs {socket} (for vLLM: --uds {socket})")
    upstream = ("unix", os.path.join(tmp, "s"))
    cmd = [c.replace("{socket}", upstream[1]) for c in cmd]
    drain = 0  # how long the server lets running requests finish once stopped (vLLM --shutdown-timeout); 0 = it aborts them
    for i, x in enumerate(cmd):
        if x.startswith("--shutdown-timeout="):
            drain = int(x.split("=", 1)[1])
        elif x == "--shutdown-timeout" and i + 1 < len(cmd):
            drain = int(cmd[i + 1])
    srv = server_says(option_pairs(cmd))  # (the command as it is started: variables already expanded by the shell)

    def gw(path, timeout=beat_s / 2, **body):
        req = urllib.request.Request(gw_url + path, data=json.dumps({"model": model, "job": job, **body}).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + token})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    if token.startswith("shared-") and (srv["places"] is None or srv["policy"] != "priority"):
        why = ("its server command does not say how many requests it runs at once (vLLM: --max-num-seqs)" if srv["places"]
               is None else f"its server starts waiting requests in the order they came (--scheduling-policy {srv['policy']}),"
               " not in the gateway's (vLLM: --scheduling-policy priority)")
        say(f"this job cannot be shared: {why}")
        for _ in range(3):  # (the gateway then starts no job of the model until its job script changes)
            try:
                gw("/gw/unregister", timeout=5, why=why, unusable=True)
                break
            except Exception:  # noqa: BLE001
                time.sleep(2)
        shutil.rmtree(tmp, ignore_errors=True)
        sys.exit(1)

    child = subprocess.Popen(cmd)
    front = ThreadingHTTPServer(("", 0), make_handler(upstream, secret))
    front.daemon_threads = True
    port = front.server_address[1]
    threading.Thread(target=front.serve_forever, daemon=True).start()

    # Between two heartbeats the worker waits at most four times: the gateway's answer, the server's socket and its
    # answer, the gateway's socket. Each is at most half the interval, so with the pause that is three intervals,
    # three quarters of the gateway's beat_ttl_s (gw: half the interval each).

    def stop(code, why="ended"):
        try:  # briefly: a gateway that is down must not shorten the time the server has to finish
            gw("/gw/unregister", timeout=3, why=why)
        except Exception:  # noqa: BLE001
            pass
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(drain + 5)  # Slurm itself kills everything after KillWait
            except subprocess.TimeoutExpired:
                child.kill()
        shutil.rmtree(tmp, ignore_errors=True)
        sys.exit(code)

    signal.signal(signal.SIGTERM, lambda *_: stop(143, "stopped by Slurm"))
    signal.signal(signal.SIGINT, lambda *_: stop(130))
    say(f"job {job}: starting {model}; listening on port {port}; heartbeat every {beat_s:.3g} s")
    ready = announced = False
    while True:
        if child.poll() is not None:
            say(f"the server ended with code {child.returncode}")
            stop(child.returncode or 1)
        ok = answers(upstream, "/v1/models", beat_s / 2)
        if not ready and not ok:
            time.sleep(2)
            continue
        if not ready:
            ready = True
            say("the server is ready; registering with the gateway")
        try:
            gw("/gw/register", port=port, secret=secret, ready=ok, **({"seats": srv["places"]} if srv["places"] else {}))
            if not announced:
                announced = True
                say("registered")
        except urllib.error.HTTPError as e:  # the gateway answered but refused: keep trying (a shared job nobody uses
            try:                               # is paid by the gateway's account and ends at its time limit; a user's own is theirs)
                why = json.loads(e.read())["error"]["message"]
            except Exception:  # noqa: BLE001
                why = str(e)
            say(f"the gateway refused the registration: {why}")
        except Exception as e:  # noqa: BLE001
            say(f"gateway not reachable: {e}")
        time.sleep(beat_s)


if __name__ == "__main__":
    main()
