# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""YAWN gateway: an OpenAI-compatible gateway for model servers that run as Slurm jobs.

  who     `llm-key` asks this gateway over a Unix socket; the kernel reports who is asking (SO_PEERCRED), so each
          cluster user gets their own key with no list to maintain. Key -> user name.
  when    a request for a model that is not running submits its job (sbatch). While the job loads the request is
          held open and answered when it is ready; while Slurm keeps the job waiting the reply is 503 with Slurm's
          reason and Retry-After. Once running, it runs until its time limit or until Slurm gives its GPU to another
          job; the gateway cancels it for another user's job waiting in its place, or, with no request for it here,
          when another model's shared job waits (they share one place).
  where   the job runs `yawn_slurm.worker`, which passes on to the model server only requests that carry the job's
          secret, and registers here; its address is taken from that connection. The job and the gateway share no
          files (the gateway shares usage.json and facts.json with the settling role only), and with `{socket}` the
          model server is never on the network.
  order   a job is sent as many requests at a time as its server runs (its job script's --max-num-seqs: the worker says
          it); the rest wait here, and the next goes to the request whose user's job Slurm would start first (their
          default account's job in its lowest QoS). A request that takes several of the server's places (n above 1, a
          list of prompts or inputs) is sent as one: its parts start in the server as places free, in the order of a
          number the gateway gives each request (vLLM's priority scheduling). While requests wait, the gateway asks Slurm
          for as many more jobs of the model as they need (they run if there is room). Its jobs are not requeued: one
          Slurm stops ends, and a request then gets a new one. Alone, one user may use every place.
  record  every request is written to a per-user log; a job's busy second is split by the places its requests hold in
          the gateway's copy of the server's places, kept by the server's rules (a part that runs keeps its place; a
          freed one goes to the waiting part with the smallest number): one whose parts wait there pays nothing.
  place   the shared jobs run in a place the site already has (a QoS, or a partition, which every other one on their GPUs
          can preempt), with the largest nice a user may give and a time limit. Others whose jobs may run in that same
          place are not preempted by them (Slurm never preempts within one): the gateway cancels a shared job when one of
          theirs waits.
  closed  while use of the shared models would count in nobody's priority (no settling role, or one that only shows the
          values it would write, or has set them back to 0), no request that does not say how long is sent to them.
Which job gets a GPU, and when it is preempted, stays Slurm's decision (the place's).

Run:  yawn-gateway config.json  (or: python3 -m yawn_slurm.gateway config.json)
"""
import sys

if sys.version_info < (3, 8):
    sys.exit("the gateway needs Python 3.8 or later (this is %d.%d)" % sys.version_info[:2])

import argparse  # noqa: E402
import errno  # noqa: E402
import functools  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import hmac  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import pwd  # noqa: E402
import re  # noqa: E402
import secrets  # noqa: E402
import select  # noqa: E402
import signal  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import stat  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime  # noqa: E402
from http.client import HTTPConnection, HTTPException  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

from yawn_slurm import facts as factsmod  # noqa: E402
from yawn_slurm.common import changeable, script_pairs, server_says, slug  # noqa: E402
from yawn_slurm.slurmcheck import NICE, check_slurm, script_value, seconds  # noqa: E402

try:
    from yawn_slurm import __version__ as VERSION
except ImportError:  # run as a plain file
    VERSION = "unknown"

DEFAULT_MSG = {
    "queued": "All GPUs are in use by other jobs. The shared model's job has the lowest priority and waits behind every"
              " other job, so it starts once a GPU is free{at}; try again later.",
    "loading": "The model is loading. Try again in about {s} seconds.",
    "restarting": "The model's job is stopping or starting again. Try again in about {s} seconds.",
    "held": "The model's job is on hold (set by an administrator or its owner). It will not start until it is released.",
    "waiting": "The model's job is waiting in Slurm (reason: {reason}). Try again later.",
    "paused": "The gateway sends no request to the shared model now: {reason}.",
    "starting": "The model was not running and is being started now. Try again in about {s} seconds.",
    "failed": "The model's last job ended before it could answer, so it is not restarted automatically for now."
              " It will be tried again in about {s} seconds. Please tell the administrators if this repeats.",
    "unusable": "The model's job script does not let the gateway share its server ({reason}), so no job of it is started"
                " until the script changes. Please tell the administrators.",
}
INTERRUPTED = {"error": {"message": "The model stopped while answering (preempted or restarted). Try again.",
                         "type": "model_interrupted", "code": "model_interrupted"}}
PATHS = {"/v1/chat/completions", "/v1/completions", "/v1/embeddings"}  # only the model API is passed on
BUSY = 503  # every "not now" reply
OLD_OWN = ("job {job} was started by an earlier llm-up, whose token would serve all of its user's own jobs and is no longer"
           " taken: stop it (llm-up {model} --stop) and start it again")
NO_RETRY = {"x-should-retry": "false"}  # (OpenAI's SDKs heed it) a reply that the same request soon after would get too
NEXT_STEP = (" To wait in your own turn instead, or for work that must not be stopped, run your own copy:"
             " llm-up {model} --time HH:MM:SS")
HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host", "authorization", "te", "upgrade"}
OWN_ORDER = {"x-vllm-priority", "x-data-parallel-rank"}  # a client's own place in a shared server: the gateway gives it
TOP_KEYS = {"listen", "url", "key_socket", "facts", "place", "shared_time_limit_min", "hold_s", "hold_loading_s",
            "queue_wait_s", "poll_s", "models", "max_body_mb",
            "client_timeout_s", "max_connections", "backend_timeout_s", "max_waiting_per_user", "beat_ttl_s"}
MODEL_KEYS = {"sbatch", "start_timeout_s", "retry_after_failure_s"}


def log(*a):
    print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), *a, file=sys.stderr, flush=True)


def expected(j):
    """' (Slurm expects about 11-13 00:42)' for a pending job with an estimate, else ''."""
    try:
        t = datetime.strptime(j["start"], "%Y-%m-%dT%H:%M:%S")
    except (TypeError, ValueError, KeyError):
        return ""
    return f" (Slurm expects about {t:%m-%d %H:%M})" if j["state"] == "PENDING" and t > datetime.now() else ""


def num(d, key, default, where="", low=0, above=False, whole=False):
    """A number from the config: a JSON number (not a string, not true or false), at least `low` (above it with
    `above`) and at most 1e9; anything else stops the start, naming the setting."""
    v = d.get(key, default)
    try:
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= low and not (above and v == low) \
            and v <= 1e9 and not (whole and v != int(v))
    except OverflowError:  # an integer too large for a float
        ok = False
    if not ok:
        limit = " and at most 1e9" if isinstance(v, (int, float)) and v > 1e9 else ""
        sys.exit(f"{where}`{key}` must be {'a whole number' if whole else 'a number'} {'above' if above else 'of at least'} {low}"
                 f"{limit}, not {json.dumps(v)}")
    return int(v) if whole else v


def text(d, key, default, where="", required=False):
    v = d.get(key, default)
    if not (isinstance(v, str) and (v or not required)) and not (v is None and default is None and not required):
        sys.exit(f"{where}`{key}` must be {'a non-empty string' if required else 'a string'}, not {json.dumps(v)}")
    if v and "\0" in v:
        sys.exit(f"{where}`{key}` cannot hold a NUL character")
    return v


def write_private(path, text, mode=0o600):
    """Replace a file atomically; only this account can read it (with mode 0o640: and its group). Its bytes reach the
    disk before it replaces the old one, and the new name after: a power cut leaves the old file or the new, whole."""
    where = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=where)  # (each writer its own: the
    try:  # poller's save and the one at the end may run at once)
        os.fchmod(fd, mode)  # exactly this mode: the gateway runs with umask 077, which would take the group's read away
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    d = os.open(where, os.O_RDONLY)
    try:
        os.fsync(d)
    except OSError as e:  # a filesystem that does not sync a directory: the file is in place all the same
        if e.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
    finally:
        os.close(d)


class Places:
    """The gateway's copy of one job's server's places (its seats), kept by the rules the server follows (vLLM's
    scheduler): a place that frees goes to a waiting part in the order of (number, order sent), and a part that runs
    keeps its place until its end is seen (the server takes no place back for a smaller number). A request is one part
    for each of its places (an answer of n, a prompt or input of a list). The gateway sees a part end when the request
    ends, or, in a streamed answer of several parts, when that part's finish_reason comes."""

    def __init__(self, seats):
        self.seats = seats
        self.reqs = {}  # request id -> [number, order sent, parts not ended, parts running]

    def fill(self):
        free = self.seats - sum(r[3] for r in self.reqs.values())
        while free > 0:
            waiting = [(r[0], r[1], rid) for rid, r in self.reqs.items() if r[2] > r[3]]
            if not waiting:
                return
            self.reqs[min(waiting)[2]][3] += 1
            free -= 1


class Meter:
    """Books busy GPU time to the users whose requests were in flight, per job (its GPU-seconds times its rate). A job's
    second is split by the places its requests hold in the copy of its server's places (Places), as Slurm makes a job pay
    for what it is given: a request alone pays the whole second, as its user's own job would, and a part that waits in
    the server holds no place and pays nothing. The copy is read and changed under this lock only (the innermost lock:
    nothing here takes the queue's or a job's)."""
    PATH = "usage.json"  # (in the gateway's working directory)

    def __init__(self, path, halflife_s):
        self.path, self.hl = path, halflife_s
        self.lock = threading.Lock()
        self.usage, self.active = {}, {}
        self.jobs, self.sent = {}, itertools.count()  # job -> Places of its server; the order requests are sent in
        self.restored = None  # (when it was saved, the usage read back): it decays from then once the half-life is known
        self.t = time.monotonic()  # time is measured with the monotonic clock: a wall-clock jump books nothing
        try:
            with open(path) as f:
                d = json.load(f)
            usage, saved = d["usage"], d["t"]

            def number(v):
                return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

            if not number(saved) or not isinstance(usage, dict) or not all(number(v) and v >= 0 for v in usage.values()):
                raise ValueError("not the form this gateway writes")
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as e:  # going on would write over
            # it: those who used the shared model would no longer pay for it, and nothing in Slurm would show that
            raise SystemExit(f"{path} cannot be read ({e!r}). It holds each user's recorded use of the shared models. Restore"
                             f" it, or move it away to start again with no recorded use")
        down = time.time() - saved  # across a restart only the wall clock is known: decay, never book
        self.usage = dict(usage)
        self.restored = (saved, dict(usage)) if down > 0 else None
        self.set_halflife(halflife_s)

    def set_halflife(self, hl):
        """Use Slurm's half-life `hl` (seconds; 0 = no decay; None = not known yet). The usage read back at the start
        decays from when it was saved once it is known, as Slurm does with its own after slurmctld was down."""
        with self.lock:
            self.hl = hl
            if hl is None or not self.restored:
                return
            saved, back = self.restored
            self.restored = None
            if hl:
                k = (1 - 0.693 / hl) ** max(0.0, time.time() - saved)  # (as Slurm decays: see _tick)
                for u, v in back.items():
                    self.usage[u] = max(0.0, self.usage.get(u, 0.0) - v * (1 - k))

    def _tick(self):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        if dt <= 0:
            return
        k = (1 - 0.693 / self.hl) ** dt if self.hl else 1.0  # Slurm's decay: 1 - 0.693 / half-life a second (minutes in Slurm)
        for u in self.usage:
            self.usage[u] *= k
        for p in self.jobs.values():  # one busy second of a job is shared by the parts that hold its places
            held = sum(r[3] for r in p.reqs.values())
            for rid, r in p.reqs.items():
                a = self.active.get(rid)
                if r[3] and a:
                    share = dt * a[2] * r[3] / held
                    self.usage[a[0]] = self.usage.get(a[0], 0.0) + share
                    a[3] += share

    def start(self, rid, user, job, weight, places=1, number=0, seats=1):
        """A request is sent to `job`: `places`: how many of the server's places it takes; `number`: its place in the
        server's order; `seats`: how many the job's server runs at once. Its parts take the places that are free."""
        with self.lock:
            self._tick()
            self.active[rid] = [user, job, weight, 0.0]
            p = self.jobs.setdefault(job, Places(max(1, seats)))
            p.seats = max(1, seats)
            p.reqs[rid] = [number, next(self.sent), max(1, places), 0]
            p.fill()

    def part_ended(self, rid):
        """One part of a request of several ended (its finish_reason came): its place goes to the next waiting part."""
        with self.lock:
            self._tick()
            a = self.active.get(rid)
            p = a and self.jobs.get(a[1])
            r = p and p.reqs.get(rid)
            if r and r[2] > 0:
                r[2] -= 1
                if r[3] > 0:  # (else a part the copy had waiting ended: the server ran it sooner than the copy has it)
                    r[3] -= 1
                p.fill()

    def copy(self, job):
        """What the copy of `job`'s server's places holds now, read under the lock: [(number, order sent, parts not
        ended, parts running)] of the requests sent to it."""
        with self.lock:
            p = self.jobs.get(job)
            return [tuple(r) for r in p.reqs.values()] if p else []

    def end(self, rid):
        with self.lock:
            self._tick()
            r = self.active.pop(rid, None)
            p = r and self.jobs.get(r[1])
            if p:
                p.reqs.pop(rid, None)
                if p.reqs:
                    p.fill()
                else:
                    del self.jobs[r[1]]
            return r[3] if r else 0.0

    def of(self, user):
        """The user's recorded use now (decayed to this moment)."""
        with self.lock:
            self._tick()
            return self.usage.get(user, 0.0)

    def cut(self, job):
        """Slurm has stopped `job`: what is still in flight on it is booked no further."""
        with self.lock:
            self._tick()
            for r in self.active.values():
                if r[1] == job:
                    r[2] = 0.0

    def save(self):  # also when nothing changed: the time in it says the gateway is alive (the settling role reports it)
        with self.lock:
            self._tick()
            data = json.dumps({"t": time.time(), "usage": self.usage})
        write_private(self.path, data, 0o640)  # the settling role reads it (through the group)


# Slurm's reasons for a pending job it is sure not to start now: job_independent's (holds are found by the word "held",
# also in their descriptions) and job_limits_check's: the partition's limits and state, the QoS's usage threshold, the
# memory limit per node (job_mgr.c; such a job is not put in the scheduler's queue). None only while just submitted (Model.fresh): a job also keeps it while Slurm tries it
# (backfill gives no reason) or before Slurm gets to it (the main scheduler stops at its depth and time)
ENDED = ("COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "PREEMPTED", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "OUT_OF_MEMORY")
BY_ITSELF = ("COMPLETED", "FAILED", "OUT_OF_MEMORY")  # the job ended by itself; any other end is something stopping it
ONLY_RUNNING = ("PREEMPTED", "TIMEOUT", "NODE_FAIL")  # Slurm ends only a running job so
NOT_TRIED = ("BeginTime", "Dependency", "DependencyNeverSatisfied", "JobArrayTaskLimit", "InvalidAccount", "InvalidQOS",
             "BurstBufferOperation", "PartitionTimeLimit", "PartitionNodeLimit", "PartitionConfig", "PartitionDown",
             "PartitionInactive", "QOSUsageThreshold", "MaxMemPerLimit")
# Slurm's reasons for a job that waits for nodes, and the starts of their descriptions (job_state_reason.c, job_scheduler.c)
ON_NODES = ("Resources", "Priority", "ReqNodeNotAvail", "Nodes required for job")
GPUS = re.compile(r"(?:^|[/:,])gpu(?:[:=,]|$)", re.I)  # a request for GPUs, as squeue shows it ("gres/gpu:a100:2", "gpu:1")
class FairQueue:
    """At most `slots` requests reach the model (the places of its serving jobs); the next goes to the waiting request
    that Slurm would start first, as `ahead(a, b)` says of two waiting requests. That request may also go beyond them
    when `extra(w)` says a job's server would start it before requests already sent there (Model.overtakes): one at a
    time, and only once every request let through is placed on a job (Model.take) or given back, so that each is
    judged with the ones before it counted."""

    def __init__(self, slots, ahead, extra=lambda w: False):
        self.slots, self.ahead, self.extra = slots, ahead, extra
        self.cv = threading.Condition()
        self.running, self.waiting, self.seq = 0, [], itertools.count()
        self.unplaced = 0  # let through, and neither placed on a job nor given back yet

    def _grant(self):
        while self.waiting:
            w = min(self.waiting, key=functools.cmp_to_key(lambda a, b: -1 if self.ahead(a, b) else 1))
            if self.running >= self.slots and (self.unplaced or not self.extra(w)):
                break
            self.waiting.remove(w)
            w["granted"] = True
            self.running += 1
            self.unplaced += 1
        self.cv.notify_all()

    def placed(self):
        """A request let through is placed on a job (and counted in its copy): the next may be judged now."""
        with self.cv:
            self.unplaced = max(0, self.unplaced - 1)
            self._grant()

    def resize(self, slots):
        """How many requests may reach the model at a time (the slots of each of its jobs that serve)."""
        with self.cv:
            self.slots = slots
            self._grant()

    def acquire(self, user, timeout, gone=lambda: False, job=None):
        """job: what Slurm weighs of this user's job ({"qos", "static"} from Gateway.eligible, "t": when the request
        came, from which it ages and by which it keeps its place, and "places": how many of a server's places it takes).
        -> "ok" (a slot was granted), "timeout" or "gone" (the caller hung up)."""
        with self.cv:
            me = dict({"t": time.monotonic()}, **(job or {}), user=user, seq=next(self.seq), granted=False)
            self.waiting.append(me)
            self._grant()
            end = time.monotonic() + timeout
            while not me["granted"]:
                left = end - time.monotonic()
                if left <= 0 or gone():
                    self.waiting.remove(me)
                    self._grant()
                    return "timeout" if left <= 0 else "gone"
                self.cv.wait(min(left, 0.5))
            return "ok"

    def release(self, placed=True):
        """A request let through is done (`placed`: it was placed on a job; else it was given back before)."""
        with self.cv:
            self.running -= 1
            if not placed:
                self.unplaced = max(0, self.unplaced - 1)
            self._grant()


def chat(x):
    """One conversation: messages, each an object with a role (as vLLM tells them apart, pooling/embed/protocol.py)."""
    return isinstance(x, list) and bool(x) and all(isinstance(i, dict) and isinstance(i.get("role"), str) for i in x)


def chats(x):
    """Several conversations, none empty."""
    return isinstance(x, list) and bool(x) and all(chat(i) for i in x)


def body_fault(path, body):
    """Why the gateway does not take a request's body as it is, or None: the fields it counts (n, stream, prompt, input,
    and an embedding's messages) in a type the server would read as another value (vLLM reads them leniently, as pydantic
    does: "8" or 8.0 as 8, "false" as false), or in a shape not known to be run as the gateway counts it, so that the
    gateway counts what the server runs, and reads the answer the way it is sent."""
    def whole(x):
        return isinstance(x, int) and not isinstance(x, bool)

    def texts(x):  # a text, texts, token ids, or lists of token ids
        return isinstance(x, str) or isinstance(x, list) and (all(isinstance(i, str) for i in x) or all(whole(i) for i in x)
                                                              or all(isinstance(i, list) and all(whole(t) for t in i) for i in x))
    n = body.get("n")
    if n is not None and not (whole(n) and n >= 1):
        return f"`n` must be a whole number of 1 or more, written as a number (not {json.dumps(n)})"
    if not path.endswith("/embeddings") and not any(body.get("stream") is v for v in (None, True, False)):  # (identity: 0 and
        # 1 are equal to false and true; an embedding is never streamed, and the server has no such field there)
        return f"`stream` must be true or false (not {json.dumps(body.get('stream'))})"
    if path == "/v1/completions" and body.get("prompt") is not None and not texts(body["prompt"]):
        return (f"`prompt` must be a text, a list of texts, a list of token ids, or a list of such lists (not"
                f" {json.dumps(body['prompt'])[:80]})")
    if path.endswith("/embeddings"):  # (vLLM 0.34 takes either: input as texts or conversations, or messages)
        inp, msgs = body.get("input"), body.get("messages")
        if inp is not None and msgs is not None:
            return "an embedding request takes `input` or `messages`, not both"
        if inp is not None and not (texts(inp) or chat(inp) or chats(inp)):
            return (f"`input` must be a text, a list of texts, a list of token ids, a list of such lists, a conversation (messages"
                    f" with a role), or a list of conversations (not {json.dumps(inp)[:80]})")
        if msgs is not None and not (chat(msgs) or chats(msgs)):
            return f"`messages` must be a conversation (messages with a role) or a list of conversations (not {json.dumps(msgs)[:80]})"
    return None


def places(path, body):
    """How many of a server's places a request takes: vLLM runs each answer of `n` and each prompt or input of a list
    as a sequence of its own, and each conversation of an embedding's list of them. 1 where the body says nothing of it
    (or what the server would refuse)."""
    def count(x):  # a list of texts, or of token lists, is several; a text or one token list is one
        return len(x) if isinstance(x, list) and x and all(isinstance(i, (str, list)) for i in x) else 1
    n = body.get("n")
    n = n if isinstance(n, int) and not isinstance(n, bool) and n >= 1 else 1
    if path.endswith("/embeddings"):  # (texts or conversations: a list of them is several; one conversation is one)
        x = body.get("input") if body.get("input") is not None else body.get("messages")
        return len(x) if chats(x) else 1 if chat(x) else count(x)
    if path == "/v1/completions":
        return n * count(body.get("prompt"))
    return n


def fingerprint(path):
    """What tells that a job script changed (its time and size), or None if it cannot be read."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


class Model:
    """One job of a model, found by its name: the first (`yawn-NAME`), which also stands for the model (its queue,
    its requests not sent yet), or an extra one (`yawn-NAME+2` ...) asked for while requests wait for a slot. All state
    here is changed under `lock`; nothing in here waits on Slurm except submit() and the scancel of housekeeping(),
    which run one command each. Locks are taken in one order: the model's queue (queue.cv), then a job's `lock`, then
    the Meter's (the copy of the job's server's places); none is taken while a later one is held."""

    def __init__(self, name, c, gw, primary=None, index=0):
        where = f"model {name!r}: "
        if not isinstance(c, dict):
            sys.exit(f"{where}its settings must be a JSON object")
        if "slots" in c:
            sys.exit(f"{where}`slots` is no longer a setting: how many requests a job's server runs at once comes from its"
                     " job script (vLLM: --max-num-seqs), which the worker in the job reads")
        unknown = set(c) - MODEL_KEYS
        if unknown:
            sys.exit(f"{where}unknown setting(s) {', '.join(sorted(unknown))}")
        if "sbatch" not in c:
            sys.exit(f"{where}`sbatch` (the job script) is missing")
        self.name, self.gw, self.c = name, gw, c
        self.primary, self.index, self.extras = primary or self, index, []  # (extras: on the first job)
        self.sbatch = os.path.expanduser(text(c, "sbatch", None, where, required=True))
        self.job_name = "yawn-" + slug(name) + (f"+{index}" if primary else "")  # how the gateway finds its job in squeue
        self.seats = None  # how many sequences this job's server runs at once (its worker reads them from the command)
        self.seats_known = None  # (on the first job) the last such number a job of the model said, for jobs on their way
        self.unusable = None  # (on the first job) (why, the job script's fingerprint): its jobs cannot be shared as it is
        self.queue = primary.queue if primary else FairQueue(1, gw.ahead, self.overtakes)
        self.partition = script_value(self.sbatch, r"^#SBATCH\s+(?:--partition[= ]|-p\s*)(\S+)")
        # what one second of the shared job costs in Slurm (its billing), read from Slurm once the job runs: a request
        # pays for its share of the busy time at that rate, as the same time in the user's own job would
        self.rate, self.rate_job = None, None
        self.load_s = None  # (on the first job) how long the model's last job took from running to ready ("about N s")
        self.start_timeout_s = num(c, "start_timeout_s", 1800, where, above=True)  # a running job not ready by then is cancelled
        self.retry_s = num(c, "retry_after_failure_s", 600, where, whole=True, above=True)  # crash-loop guard (also sent as Retry-After)
        self.lock = threading.Lock()
        self.job = None  # dict(id, state, reason, node, start) as last seen in squeue, or None
        self.running_since = None  # (job id, monotonic time it was first seen RUNNING, whether the gateway saw it start)
        self.submitted = None  # {"job", "mark", "t"}: the last job submitted (mark: its own, in its token)
        self.backend = None  # {"job", "host", "port", "secret", "beat", "ready"}: where the job's worker listens
        self.ready_job = None  # id of the job last seen ready
        self.ready_t = 0.0
        self.served = None  # (job id, when housekeeping last saw it serve)
        self.stopping = None  # id of a job being cancelled
        self.slurm_stopped = None  # id of a job Slurm stopped (its worker said so, or Slurm's record of how it ended)
        self.failure = None  # (job id, time): that job ended without (or right after) becoming ready
        self.ran = None  # id of the job last seen RUNNING
        self.unstarted = 0  # jobs in a row that left the queue before they were seen running
        self.active = 0  # (on the first job) requests for the model not sent yet: held while it starts, or waiting for a slot
        self.active_places = {}  # (on the first job) places -> how many of those requests take that many of a server's places
        self.inflight = 0  # requests sent to this job (their parts are in the Meter's copy of its server's places)
        self.said_unusable = None  # id of this job's last job whose worker said it cannot be shared
        self.cancelled = False  # (an extra job) the gateway cancelled it
        self.grow_after = 0.0  # (on the first job) no extra job is asked for before this time

    # ---- what Slurm says (called by the poller) ----
    def observe(self, j, t_query, ended=None):
        """`j`: the job as squeue shows it now, or None; `ended`: {job id: state} of the gateway's jobs that ended (Slurm
        keeps them for MinJobAge)."""
        with self.lock:
            if self.submitted and self.submitted["t"] > t_query:
                return  # this squeue started before the sbatch: it cannot know the new job
            prev, self.job = self.job, j
            sub = self.submitted
            if j and sub and j["id"] == sub["job"] and j["mark"] != sub["mark"] and not sub.get("told"):
                sub["told"] = True  # (once a job)
                log(f"{self.name}: Slurm shows job {j['id']} with the comment {j['mark']!r}, not the mark the gateway gave it (a"
                    " job_submit plugin?): after a restart, the gateway cannot know the token of such a job, and its worker cannot"
                    " register (docs/getting-started.md, What the gateway assumes)")
            if j and j["state"] == "RUNNING":
                if not self.running_since or self.running_since[0] != j["id"]:  # seen start: it waited, or was submitted here
                    seen = bool(prev and prev["id"] == j["id"]) or bool(self.submitted and self.submitted["job"] == j["id"])
                    self.running_since = (j["id"], time.monotonic(), seen)
                self.ran, self.unstarted = j["id"], 0
            else:
                self.running_since = None
            if j and j["state"] == "CONFIGURING":
                self.ran = j["id"]  # it has its nodes (a prolog runs, or they power up)
            if prev and (not j or j["id"] != prev["id"]):  # that job is gone
                end = (ended or {}).get(prev["id"])  # how it ended, in Slurm's words; unknown if Slurm no longer keeps it
                if end and end not in BY_ITSELF and (self.ran == prev["id"] or end in ONLY_RUNNING):
                    self.slurm_stopped = prev["id"]  # it ran and was stopped (preempted, its time limit, a node, a cancel)
                if self.backend and self.backend["job"] == prev["id"]:
                    self.backend = None
                if self.stopping == prev["id"]:  # cancelled by the gateway itself: not a failure
                    self.stopping = None
                    if self.submitted and self.submitted["job"] == prev["id"]:
                        self.submitted = None
                elif self.slurm_stopped == prev["id"]:  # Slurm stopped it: no failure
                    pass
                elif self.ready_job == prev["id"] and time.monotonic() - self.ready_t < 60:
                    # it answered and died within a minute: treat like a job that never answered
                    self.failure = (prev["id"], time.monotonic())
                    log(f"{self.name}: job {prev['id']} ended right after becoming ready; no new job for {self.retry_s}s")

    def set_backend(self, b):
        """The job's worker registered (called with the lock held)."""
        run = self.running_since if self.running_since and self.running_since[0] == b["job"] else None
        if run and self.ready_job != b["job"]:  # newly seen serving (a job runs once: it is not requeued). A worker registers
            self.ready_job = b["job"]  # only once its server has answered, so a registration not ready now (after a restart
            if b["ready"] and run[2]:  # of the gateway) still says the job served: its timeout is not counted as a failure.
                self.ready_t = time.monotonic()  # (the gateway saw it start: how long loading took, and "ready just now")
                self.primary.load_s = self.ready_t - run[1]
            if b["ready"]:
                log(f"{self.name}: job {b['job']} is ready at {b['host']}:{b['port']}")
        self.backend = b
        if b.get("seats"):
            self.seats = self.primary.seats_known = b["seats"]

    def replicas(self):
        """(on the first job) the model's jobs: the first and the extra ones."""
        return [self] + list(self.extras)

    def ready(self):
        """(job, backend) if this job serves now, else None."""
        with self.lock:
            j, b = self.job, self.fresh_backend()
            if j and b and b["job"] == j["id"] and b["ready"] and j["state"] == "RUNNING" and j["id"] not in (self.stopping, self.slurm_stopped):
                return j, dict(b)
            return None

    def cap(self):
        """How many sequences this job's server runs at once (the model's last known number while it has not said)."""
        return self.seats or self.primary.seats_known or 1

    def load(self, job):
        """The parts not ended of the requests sent to `job` (this job's), in the copy of its server's places."""
        return sum(left for _, _, left, _ in self.gw.meter.copy(job))

    def room(self, job, number):
        """Whether a request numbered `number` may go to `job` (this job's) beyond its server's seats, as the copy of its
        places says: (a) a part waits there with a larger number (the server would start this one before it), (b) the
        parts the server starts before this one (a smaller number, or the same one sent earlier) are fewer than its
        seats, and (c) fewer than twice its seats requests are sent to it. Without (a) it gains nothing there; without
        (b) and (c), a later request of a user Slurm starts first could be kept out by it."""
        cap = self.cap()
        if self.inflight >= 2 * cap:
            return False
        parts = self.gw.meter.copy(job)
        later = any(n > number and left > run for n, _, left, run in parts)
        return later and sum(left for n, _, left, _ in parts if n <= number) < cap

    def overtakes(self, w):
        """(on the first job; FairQueue.extra, under the queue's lock) Whether the waiting request `w`, the next in
        Slurm's order, may go beyond the slots: a serving job, full, has room for it (room)."""
        if self.gw.paused_why:
            return False
        number = self.gw.number(w, self.partition)
        return any(x.inflight >= x.cap() and x.room(r[1]["job"], number) for x in self.replicas() for r in [x.ready()] if r)

    def take(self, w=None, rid=None):
        """(on the first job) a job to send the request `w` to now (its user, factor and places), counted for it at once
        (begin) and put in the copy of its server's places (Meter.start), and its backend: of the jobs that serve and have
        a free slot, the one with the fewest parts in its copy, then the fewest sent (each request as near alone as it can
        be, as in its user's own job; the payment is shared per job); else one with room for it beyond its seats (room).
        Picked and counted under the queue's lock, so that two requests granted together go to two jobs, and never both
        to one job's last slot; `w` gets its number. (None, None) if none can take it: then a job stopped answering since the slots were
        counted, and they are counted again, so that the next requests wait for a slot instead of being let through to
        none."""
        number = self.gw.number(w, self.partition) if w else 0
        if w is not None:
            w["number"] = number
        with self.queue.cv:  # (the order resize_queue takes them in too: the queue's lock, then each job's)
            serving = [(x, r) for x in self.replicas() for r in [x.ready()] if r] if not self.gw.paused_why else []
            for fits in (lambda x, b: x.inflight < x.cap(), lambda x, b: w is not None and x.room(b["job"], number)):
                for x, (j, b) in sorted(serving, key=lambda xr: (xr[0].load(xr[1][1]["job"]), xr[0].inflight)):
                    if fits(x, b) and x.begin(b):  # (begin: False if the job started stopping meanwhile)
                        if w is not None and rid is not None:
                            self.gw.meter.start(rid, w.get("user"), b["job"], (1.0 if x.rate is None else x.rate) * w.get("factor", 1.0),
                                                places=w.get("places", 1), number=number, seats=x.cap())
                        self.resize_queue()  # (counted with it: slots, and the next waiting request, looked at now)
                        self.queue.placed()
                        return x, b
            self.resize_queue()  # (the queue's lock is held again: it can be)
        return None, None

    def counts(self):
        """(on the first job) -> (how many of its jobs serve, the requests still running on its jobs that do not)."""
        serving = held = 0
        for x in self.replicas():
            if x.ready():
                serving += 1
            else:
                held += x.inflight  # e.g. a job Slurm stops, finishing them: they keep their slots till then
        return serving, held

    def unmet(self):
        """(on the first job) -> (the places the model's requests not sent yet take beyond the free places of its serving
        jobs, as their copies have them, how many of its jobs serve). A request takes at most a server's seats."""
        with self.lock:  # (copied under the lock that guards them, then counted)
            want_places, active = dict(self.active_places), self.active
        on = [(x, r[1]["job"]) for x in self.replicas() for r in [x.ready()] if r]
        cap = max((x.cap() for x, _ in on), default=self.seats_known or 1)
        free = sum(max(0, x.cap() - x.load(job)) for x, job in on)
        want = sum(min(k, cap) * n for k, n in want_places.items())
        want += max(0, active - sum(want_places.values()))  # (any not counted by places: one each)
        return max(0, want - free), len(on)

    def resize_queue(self):
        """(on the first job) the slots are those of the model's jobs that serve (at least one job's; a job sent more
        than its seats counts what it was sent, so that this takes no other job's free seat), and those still taken on
        its jobs that do not."""
        with self.queue.cv:  # counted and set at once (the poller and a registration may both do it)
            serving, held = self.counts()
            on = sum(max(x.cap(), x.inflight) for x in self.replicas() if x.ready())
            self.queue.resize((on if serving else self.cap()) + held)

    def grow(self):
        """(on the first job; called by the poller) Ask Slurm for as many more jobs of the model as the requests not sent
        yet need (held while a job starts or loads, or waiting for a slot), beyond the free slots of its serving jobs,
        less those on their way: a job of the model that waits, starts or loads (not one that is gone, one Slurm or the
        gateway is stopping, or one that served and stopped answering). None while no job of the model serves
        or comes: then the first job is submitted by a request, with its guard against a crash loop. Slurm decides whether they run (room, the gateway's limits), as for anyone's
        job. In doubt more are asked: one that does not run is cancelled, one that runs is standby. If Slurm refuses
        one, or one fails, none is asked for retry_after_failure_s. None while Slurm's settings would not take a shared
        job's GPU back at once (Gateway.check_standby)."""
        if time.monotonic() < self.grow_after or self.gw.paused_why or self.gw.yielded_to(self.name):
            return
        coming = sum(1 for x in self.replicas() if x.job and not x.ready() and x.job["id"] not in (x.stopping, x.slurm_stopped, x.ready_job))
        short, serving = self.unmet()
        if not serving and not coming or not self.seats_known:  # no job of the model serves or comes (the first job's own
            return  # submission, and its guard), or none has said yet how many its server runs at once
        for _ in range(-(-short // self.seats_known) - coming):
            used = {x.index for x in self.extras}
            x = Model(self.name, self.c, self.gw, primary=self, index=next(i for i in itertools.count(2) if i not in used))
            with x.lock:
                if not x._submit():  # Slurm refused it (e.g. a limit on the gateway's account): not asked again at once
                    self.grow_after = time.monotonic() + self.retry_s
                    return
            self.extras.append(x)

    def fresh_backend(self):
        b = self.backend
        return b if b and time.monotonic() - b["beat"] < self.gw.beat_ttl_s else None

    def status(self):
        """(on the first job) -> ("ready", job, backend) if a job of the model serves, or (kind, seconds_to_wait, job)
        with kind in queued/held/waiting/restarting/loading/starting/failed. Reads what the poller saw; may
        submit."""
        for x in self.replicas():
            served = x.ready() if not self.gw.paused_why else None  # (none is sent to while paused)
            if served:
                return ("ready",) + served
        j = self.job
        if not j or j["id"] == self.slurm_stopped and j["id"] != self.stopping:  # the first job is gone, or Slurm stops it
            for x in self.extras:  # an extra job that comes answers for the model (None: it is gone meanwhile)
                st = x.job and x.state()
                if st:
                    return st
        return self.state()

    def state(self):
        """status() of this job alone, when it does not serve (may submit it; an extra job: None if it is gone)."""
        with self.lock:
            now = time.monotonic()
            j = self.job
            if not self.gw.slurm_fresh():
                return ("waiting", 15, dict(id=j and j["id"], state="UNKNOWN", reason="Slurm is not answering",
                                            node="", start="N/A"))
            load = self.primary.load_s or 30
            if j and j["id"] == self.slurm_stopped and j["id"] != self.stopping:
                j = None  # Slurm is stopping it, and it is not requeued: a request goes to a new job now
            if self.gw.paused_why:  # none is started (an extra one: _submit refuses it) and none is sent to (Gateway.paused_why)
                return ("paused", 60, dict(id=j and j["id"], state=j["state"] if j else "UNKNOWN", node="", start="N/A",
                                           reason=f"{self.gw.paused_why}; --check says more"))
            why = self.primary.unusable_why()
            if why and j is None:  # its worker said so and ended: none is started again until the job script changes
                return ("unusable", 60, dict(id=None, state="UNKNOWN", node="", start="N/A", reason=why))
            other = self.gw.yielded_to(self.name)
            if j is None and other and self.primary is self:  # (a new job would only be let go again while that one waits)
                return ("waiting", 30, dict(id=None, state="PENDING", node="", start="N/A", reason=(
                    f"its job was cancelled for job {other} of another user, which waits for GPUs in the shared jobs' place; a new"
                    " one is asked for once that one no longer waits")))
            if j is None:
                if self.primary is not self:
                    return None  # an extra job that is gone: the poller drops it, and the model's first job answers
                if self.submitted and self.submitted["job"] == self.said_unusable:  # it said why and ended: no failure,
                    self.submitted, self.ran, self.unstarted = None, None, 0  # (and none is started while that holds)
                if self.submitted and self.slurm_stopped == self.submitted["job"]:
                    self.slurm_stopped = None  # it was stopped by Slurm, not broken: submit again
                    log(f"{self.name}: job {self.submitted['job']} was stopped by Slurm; submitting again")
                    return ("starting", int(load), None) if self._submit() else ("failed", 60, None)
                if self.failure and (not self.submitted or self.failure[0] == self.submitted["job"]):
                    left = int(self.failure[1] + self.retry_s - now)
                    if left > 0:
                        return ("failed", left, None)
                elif self.submitted and self.submitted["job"] != self.ready_job:
                    # the last job submitted is gone and never became ready
                    if self.ran == self.submitted["job"] or self.unstarted:
                        # it crashed or was cancelled while starting, or it is the second in a row that never
                        # started. Do not resubmit on every request (a crash loop takes a GPU again and again).
                        self.failure = (self.submitted["job"], now)
                        log(f"{self.name}: job {self.submitted['job']} ended before it was ready; no new job for {self.retry_s}s")
                        return ("failed", self.retry_s, None)
                    # it left the queue before it ran (someone cancelled it while it waited): submit again, once
                    self.unstarted += 1
                    log(f"{self.name}: job {self.submitted['job']} left the queue before it started")
                return ("starting", int(load), None) if self._submit() else ("failed", 60, None)
            if j["id"] == self.stopping or j["state"] == "COMPLETING":
                return ("restarting", 30, j)
            if j["state"] == "RUNNING":
                up = now - self.running_since[1] if self.running_since else 0
                return ("loading", max(10, int(load - up)), j)
            if "HOLD" in j["state"] or "held" in j["reason"].lower():
                return ("held", 60, j)  # REQUEUE_HOLD, RESV_DEL_HOLD, or a pending job held by a user or admin
            if j["state"] in ("PENDING", "REQUEUED", "CONFIGURING"):
                r = j["reason"]  # say what Slurm says: only Resources/Priority mean "the GPUs are busy"
                if j["state"] == "CONFIGURING":
                    return ("restarting", 30, j)
                if r in ("Resources", "Priority", "None", "submitted", ""):
                    return ("queued", 60, j)  # j["start"] holds Slurm's estimate while pending
                return ("waiting", 60, j)  # a reservation (maintenance), a limit, a dependency ...
            return ("queued", 30, j)  # SUSPENDED and the like: reported as queued

    def unusable_why(self):
        """(on the first job) Why its jobs cannot be shared as the job script is (its worker said so), or None: once the
        script changes, a job is tried again."""
        u = self.unusable
        if u and fingerprint(self.sbatch) != u[1]:
            self.unusable = u = None
        return u and u[0]

    def _submit(self):
        """sbatch the model's job (called with the lock held). The worker in the job gets a token to prove itself."""
        place = self.gw.place
        if self.gw.paused_why or self.primary.unusable_why() or not place:  # (Gateway.paused_why; a job its worker would end at once)
            return None
        mark = secrets.token_hex(8)  # this job's own: its token proves nothing for another job
        token = self.gw.shared_token(self.name, mark)
        fp = fingerprint(self.sbatch)  # (Slurm runs the job script as it is now: if its worker says it cannot be shared, this one)
        env = {**os.environ, "YAWN_MODEL": self.name, "YAWN_GATEWAY": self.gw.url, "YAWN_TOKEN": token,
               "YAWN_BEAT_S": str(self.gw.beat_ttl_s / 4)}  # a round of the worker takes at most three of these
        try:
            r = subprocess.run(["sbatch", "--parsable", "--export=ALL", "--no-requeue", f"--nice={NICE}", f"--time={self.gw.time_min:g}",
                                f"--qos={place[1]}" if place[0] == "QoS" else f"--partition={place[1]}", "-J", self.job_name,
                                "--comment", mark, self.sbatch], capture_output=True, text=True, timeout=60, env=env)
            jid = r.stdout.strip().split(";")[0]
            if r.returncode != 0 or not jid:
                raise OSError(r.stderr.strip() or f"exit {r.returncode}")
        except (OSError, subprocess.SubprocessError) as e:
            log(f"{self.name}: sbatch failed: {e}")
            return None
        log(f"{self.name}: submitted job {jid}")
        self.submitted = {"job": jid, "mark": mark, "t": time.monotonic(), "fp": fp}
        self.job = dict(id=jid, state="PENDING", reason="submitted", node="", start="N/A")
        self.failure = None
        return jid

    def begin(self, backend):
        """A request is about to use `backend`: False if the job is being stopped meanwhile; else it counts for the job."""
        with self.lock:
            b = self.backend
            if not b or b["job"] != backend["job"] or self.stopping == b["job"]:
                return False
            self.inflight += 1
            return True

    def end(self, rid=None):
        """A request sent to this job is done (taken out of the copy of its server's places by Meter.end first); its slot
        is released next. The model's slots are counted again first, so that a slot it held on a job that no longer
        serves is not handed to a serving job beyond that job's slots."""
        with self.lock:
            self.inflight -= 1
        self.primary.resize_queue()

    def drop_backend(self, job):
        """The worker of `job` failed during a request: do not use it until it registers again."""
        with self.lock:
            if self.backend and self.backend["job"] == job:
                self.backend = None

    def fresh(self, j):
        """Whether `j` is the job the gateway submitted less than hold_s ago: Slurm may not have looked at it yet. The
        gateway holds requests that long before it says the job is queued."""
        sub = self.submitted  # (read once: the poller may set it back to None meanwhile)
        return bool(sub) and sub["job"] == j["id"] and time.monotonic() - sub["t"] < self.gw.hold_s

    def waits_for_room(self):
        """Where idle shared jobs make room for this model's waiting job: a "node" of its partition when Slurm says it
        waits for nodes (ON_NODES), else "any" node (a limit, licenses, no reason yet: in doubt more is let go, which
        costs only a reload). None when it does not wait, or Slurm is sure not to start it now (NOT_TRIED), so that
        room would not help it, or it is just submitted and Slurm has not given it a reason yet (fresh)."""
        j = self.job
        if not j or j["state"] != "PENDING":
            return None
        r = j["reason"]
        if r in NOT_TRIED or "held" in r.lower() or (r in ("None", "submitted") and self.fresh(j)):
            return None
        return "node" if r.startswith(ON_NODES) else "any"

    def let_go(self, why):
        """Cancel this job while it runs, requests sent to it or not (they get the server's --shutdown-timeout to finish, as
        when Slurm stops it): someone else's job waits for GPUs in the same place, where Slurm does not preempt it."""
        with self.lock:
            j = self.job
            if not j or self.stopping == j["id"] or j["state"] not in ("RUNNING", "CONFIGURING"):
                return False
            self.stopping, self.backend, self.cancelled = j["id"], None, True  # from here on no request is sent to it
        self.scancel(j, why)
        return True

    def scancel(self, j, why):
        try:
            r = subprocess.run(["scancel", j["id"]], capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                raise OSError(r.stderr.strip() or f"exit {r.returncode}")
            log(f"{self.name}: cancelled job {j['id']} ({why})")
        except (OSError, subprocess.SubprocessError) as e:
            log(f"{self.name}: scancel {j['id']} failed: {e}")
            with self.lock:
                self.stopping = None

    def housekeeping(self, wanted=False, short=0):
        """Called by the poller: cancel a job that runs but has not served for start_timeout_s, not yet ready (a model
        that cannot load) or no longer answering, with no request sent to it: it holds a GPU and makes every request
        wait for nothing, and cancelling it costs nobody anything (standby is owed nothing; a new job is asked for by
        the next request, unless it never served). A shared job is otherwise left alone, as anyone's job may take its
        GPU, except for another model's shared job (`wanted`: one waits for room this job holds): they share one place,
        and Slurm never preempts within one (nor, at priority 1, by WITHIN). So the gateway lets it go when no request for it is in the gateway
        (none sent to it, none of the model held or waiting for a slot), ready or not; and so it does while Slurm's
        settings would not take a shared job's GPU back at once (Gateway.check_standby). An extra job that does not
        run yet is cancelled once no request waits for a slot."""
        with self.lock:
            j, now = self.job, time.monotonic()
            if not j or self.stopping == j["id"]:
                return
            b = self.fresh_backend()
            why = None
            if j["state"] == "RUNNING":
                ready = b and b["job"] == j["id"] and b["ready"]
                if ready:
                    self.served = (j["id"], now)
                since = self.served[1] if self.served and self.served[0] == j["id"] else self.running_since and self.running_since[1]
                if not ready and since and now - since > self.start_timeout_s and not self.inflight:
                    if self.ready_job == j["id"]:  # it served: not broken for good, so the next request asks for a new one
                        why = f"it served, then did not answer for {self.start_timeout_s}s"
                    else:
                        why = f"not ready after {self.start_timeout_s}s"
                        self.failure = (j["id"], now)
                elif (wanted or self.gw.paused_why) and not self.inflight and not self.primary.active:
                    why = ("no request for it in the gateway, and " + ("another model's shared job waits for room it holds"
                           if wanted else f"the shared models are paused: {self.gw.paused_why}"))
            elif self.gw.paused_why and not self.primary.active:
                why = f"no request for it in the gateway, and the shared models are paused: {self.gw.paused_why}"
            elif self.primary is not self and not short:
                why = "an extra job of the model, and no request waits for a slot any more"
            if not why:
                return
            self.stopping, self.backend = j["id"], None  # from here on no request is sent to it
            self.cancelled = not (self.failure and self.failure[0] == j["id"])  # (cancelled because it failed: not this)
        self.scancel(j, why)


class KeysUnavailable(Exception):
    """The keys file could not be read and no earlier copy is known: not the caller's fault (503, not 401)."""


def private_place(path, remove=True):
    """Refuse a socket path in a directory others can write to (e.g. /tmp): they could create it first and collect keys.

    The directory must belong to this account (or root) and not be writable by group or others. A stale socket of this
    account is removed; one that a running process still answers on is not.
    """
    d = os.path.dirname(os.path.abspath(path))
    try:
        st = os.stat(d)
    except OSError as e:
        sys.exit(f"cannot use {path}: its directory is not there or not readable ({e})")
    if st.st_uid not in (os.getuid(), 0) or st.st_mode & 0o022:
        sys.exit(f"refusing to use {path}: its directory {d} can be written by others (use a directory only this account can"
                 " write to)")
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(lst.st_mode) or lst.st_uid != os.getuid():
        sys.exit(f"refusing to replace {path}: it is not a socket owned by this account")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(2)
        try:
            s.connect(path)
        except (ConnectionRefusedError, FileNotFoundError):
            pass  # nobody listens there: a leftover
        except OSError as e:  # e.g. a full backlog: someone may still be listening
            sys.exit(f"refusing to replace {path}: cannot tell whether a process is listening on it ({e})")
        else:
            sys.exit(f"refusing to replace {path}: a running process (another gateway?) is listening on it")
    if remove:
        os.remove(path)


class Gateway:
    def __init__(self, cfg):
        unknown = set(cfg) - TOP_KEYS
        if unknown:
            sys.exit(f"unknown setting(s) in the config: {', '.join(sorted(unknown))}")
        if not isinstance(cfg.get("models"), dict) or not cfg["models"]:
            sys.exit("the config needs `models`: {\"MODEL NAME\": {\"sbatch\": \"/path/to/job/script\"}}")
        a = self.listen = text(cfg, "listen", "127.0.0.1:8080")  # one TCP address: users and compute nodes reach it
        text(cfg, "key_socket", None, required=True)  # keys come from the kernel's word on who asks (opened by main())
        if not re.fullmatch(r".+:[0-9]+", a):
            sys.exit(f"listen: {a!r} is not HOST:PORT")
        host, port = a.rsplit(":", 1)
        if ":" in host:
            sys.exit(f"listen: {a!r}: IPv6 addresses are not supported; use an IPv4 address or a host name")
        if not 0 < int(port) < 65536:
            sys.exit(f"listen: {a!r}: the port must be 1-65535")
        url = text(cfg, "url", None)
        if url and not re.match(r"https?://", url, re.I):
            sys.exit(f"url: {url!r} must start with http:// or https://")
        self.url = (url or "http://" + self.listen).rstrip("/")  # where jobs and users reach the gateway
        self.poll_s = num(cfg, "poll_s", 5, above=True)
        self.beat_ttl_s = num(cfg, "beat_ttl_s", 45, above=True)  # a worker that has not registered for this long is not used
        self.max_waiting = num(cfg, "max_waiting_per_user", 64, low=1, whole=True)
        hl = self.halflife()  # usage decays as Slurm's own does
        self.meter = Meter(Meter.PATH, hl)  # files live in the working directory
        self.say_halflife(hl)
        self.models = {n: Model(n, c, self) for n, c in cfg["models"].items()}
        names = [m.job_name for m in self.models.values()]
        if len(set(names)) != len(names):
            sys.exit(f"two model names give the same job name ({', '.join(sorted(n for n in names if names.count(n) > 1))})")
        self.keys_path, self.ledger_path, self.job_secret_path = "keys.json", "ledger.jsonl", "job.secret"
        self.job_secret = None  # made on first use (`--check` writes nothing)
        self.marks_path = "own_marks.txt"  # which job each own job's mark was first registered for (write_mark)
        self.marks, self.job_marks = self.read_marks()
        self.unsynced = set()  # (mark, job) bound in memory whose line could not be written yet: written at its next registration
        self.marks_lock = threading.Lock()  # (marks, job_marks, unsynced, and marks_path)
        self.facts_path = text(cfg, "facts", None)  # where a settling role writes the facts (else they are read here)
        self.facts, self.facts_seen, self.facts_err = None, None, None  # yawn_slurm.facts: who may use what, the order, own jobs
        self.settle_said = None  # what the settling role's last run said went wrong, as logged
        self.node_cache = {}  # a node list or a partition -> its node names (scontrol), asked again every 12 polls
        self.fsterm = {}  # user -> the fair-share part of their job's priority (from the facts): the order between users
        self.preempts = {}  # QoS -> the QoS it can preempt (from the facts)
        self.standby_why = None  # the checks the shared jobs' place rests on that fail now (check_standby), or None
        self.place_name = text(cfg, "place", None)  # the QoS (or partition) the config names for the shared jobs, if any
        self.place = None  # ("QoS" or "partition", name): where the shared jobs go, as check_standby found it
        self.time_min = num(cfg, "shared_time_limit_min", 60, whole=True, above=True)  # a shared job's time limit
        self.yielded = {}  # another user's job waiting in the place -> {model: its job let go for it} (yield_place)
        self.standby_unread = False  # (check_standby could not read Slurm's settings at its last try: said once)
        self.hold_s = num(cfg, "hold_s", 20, above=True)  # how long to keep a request open while its job is just starting
        self.hold_loading_s = num(cfg, "hold_loading_s", 300, above=True)  # ... while the job runs and the model loads
        self.queue_wait_s = num(cfg, "queue_wait_s", 600, above=True)  # ... while waiting for a slot behind other requests
        self.backend_timeout_s = num(cfg, "backend_timeout_s", 600, above=True)  # ... for the model to send the next bytes
        self.waiting = {}  # user -> requests waiting here, for any model: held while it is not ready, or for a slot
        self.waiting_lock = threading.Lock()
        self.max_body_mb = num(cfg, "max_body_mb", 32, above=True)
        self.max_body = int(self.max_body_mb * 2 ** 20)
        self.client_timeout_s = num(cfg, "client_timeout_s", 60, above=True)  # a client that sends nothing for this long is dropped
        most = num(cfg, "max_connections", 512, low=1, whole=True)
        self.conn_slots = threading.BoundedSemaphore(most)  # every connection, counted as it is taken in
        # Kept for the workers (registrations, heartbeats, their word that a job ends): an eighth, at most 64, at least one
        # once there are two. A worker holds one connection at a time, for a moment, so this is a heartbeat of each of
        # many jobs at once; were clients to hold them all, every job would miss its beats and be taken for not answering,
        # and new requests held for it would hold more.
        self.reserved = min(64, max(1, most // 8)) if most > 1 else 0
        self.client_slots = threading.BoundedSemaphore(most - self.reserved)  # (requests of clients: what is left)
        self.keys_lock = threading.Lock()
        self.ledger_lock = threading.Lock()
        self.rid = itertools.count()
        self.keys = None  # ((mtime_ns, size, inode), {key: user}): the keys file as last read
        self.salt_key = secrets.token_bytes(32)  # new at every start: cached prefixes simply miss once
        self.own = {}  # (user, model name) -> backend of that user's own job
        self.own_old = {}  # (user, model name) -> a job of theirs whose token is of the form before marks (refused)
        self.own_lock = threading.Lock()
        self.slurm_ok_t = None  # monotonic time of the last squeue that worked
        self.started = time.monotonic()  # (the requests' numbers count their age from here)

    @staticmethod
    def secret(path):
        """A secret kept across restarts, readable by this account only."""
        try:
            with open(path) as f:
                s = f.read().strip()
            if len(s) == 64:
                return bytes.fromhex(s)
        except (OSError, ValueError):
            pass
        s = secrets.token_hex(32)
        write_private(path, s)
        return bytes.fromhex(s)

    # ---- Slurm: one squeue for everything, in the background ----
    def slurm_fresh(self):
        return self.slurm_ok_t is not None and time.monotonic() - self.slurm_ok_t < max(30, 6 * self.poll_s)

    def poll_once(self):
        t0 = time.monotonic()
        try:
            def run(args, timeout, env=None):
                r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=env)
                if r.returncode != 0:
                    raise OSError(r.stderr.strip() or f"exit {r.returncode}")
                return r.stdout
            rows = factsmod.records(["squeue", "-a", "-h", "-t", "all", "-u", pwd.getpwuid(os.getuid()).pw_name],
                                    "%i|%j|%T|%r|%N|%S|%k", 60, run)  # (a name or comment cannot add a job)
        except (OSError, subprocess.SubprocessError) as e:
            # "squeue failed" is not "there is no job": keep the last known state, and never submit on a transient Slurm error
            return log(f"squeue failed ({e}); keeping the last known state")
        seen, ended = {}, {}
        for f in rows:
            if f[2] in ENDED:
                ended[f[0]] = f[2]
            else:
                seen.setdefault(f[1], []).append(dict(id=f[0], state=f[2], reason=f[3], node=f[4], start=f[5],
                                                      mark="" if f[6] == "(null)" else f[6]))
        for m in self.models.values():
            known = {x.job_name for x in m.extras}  # extra jobs in squeue the gateway does not know: it restarted
            m.extras += [Model(m.name, m.c, self, primary=m, index=int(n.rsplit("+", 1)[1])) for n in seen
                         if n.startswith(m.job_name + "+") and n.rsplit("+", 1)[1].isdigit() and n not in known]
            for x in m.replicas():
                sub = x.submitted and x.submitted["job"]  # the one it submitted (another of the name may still be stopping),
                jobs = sorted(seen.get(x.job_name, []), key=lambda j: (j["id"] != sub, j["state"] != "RUNNING"))  # or a running one
                x.observe(jobs[0] if jobs else None, t0, ended)
                if jobs and jobs[0]["state"] == "RUNNING" and x.rate_job != jobs[0]["id"]:
                    self.read_rate(x, jobs[0])
                elif jobs and jobs[0]["state"] == "COMPLETING":
                    self.meter.cut(jobs[0]["id"])  # Slurm counts no usage of a completing job: nor of its requests
            gone = [x for x in m.extras if not x.job and not (x.submitted and x.submitted["t"] > t0)]
            if any(x.failure or not x.cancelled and not x.slurm_stopped and x.ready_job is None and not x.said_unusable
                   for x in gone):  # it failed (not one that said it cannot be shared)
                m.grow_after = time.monotonic() + m.retry_s
            m.extras = [x for x in m.extras if x not in gone]
        self.slurm_ok_t = time.monotonic()
        self.update_facts(full=False)  # (the users' own jobs: a new one may register)

    def halflife(self):
        """Slurm's PriorityDecayHalfLife in seconds (0 = no decay; Slurm's default is 7 days), or None while Slurm cannot
        be asked: then usage does not decay until it can (a guessed half-life would differ from the user's own jobs)."""
        conf = self.slurm_conf()
        if not conf:
            return None
        hl = conf.get("PriorityDecayHalfLife")
        return seconds(hl) if hl is not None else 7 * 86400

    def say_halflife(self, hl):
        log("Slurm's half-life is not known yet; usage does not decay until it is" if hl is None else
            f"usage decays with Slurm's half-life: {hl / 86400:g} days" if hl else "usage does not decay (Slurm's half-life is 0)")

    def slurm_conf(self, again=False):
        """`scontrol show config` as a dict: read once, and again every 12 polls (again=True). When Slurm cannot be asked,
        the copy read before ({} if there is none)."""
        if again or getattr(self, "_conf", None) is None:
            try:
                r = subprocess.run(["scontrol", "show", "config"], capture_output=True, text=True, timeout=30)
                if r.returncode != 0:
                    raise OSError(r.stderr.strip() or f"exit {r.returncode}")
                self._conf = {k.strip(): v.strip() for k, sep, v in (line.partition("=") for line in r.stdout.splitlines()) if sep}
            except (OSError, subprocess.SubprocessError) as e:
                log(f"cannot read Slurm's settings ({e}); asked again when they are needed")
                return getattr(self, "_conf", None) or {}
        return self._conf

    def nodes(self, spec, partition=False):
        """The node names of a node list (`scontrol show hostnames`), or of a partition (its Nodes; every
        partition's when the job script names none). Remembered until the next 12 polls; None, and not remembered, if
        Slurm cannot say now."""
        key = (spec, partition)
        if key not in self.node_cache:
            try:
                if partition:
                    r = subprocess.run(["scontrol", "show", "partition"] + ([spec] if spec else []) + ["-o"],
                                       capture_output=True, text=True, timeout=30)
                    lists = [t[6:] for t in r.stdout.split() if t.startswith("Nodes=") and t[6:] not in ("", "(null)")]
                    names = [self.nodes(x) for x in lists]
                    if r.returncode != 0 or None in names:
                        return None
                    self.node_cache[key] = set().union(*names)
                else:
                    r = subprocess.run(["scontrol", "show", "hostnames", spec], capture_output=True, text=True, timeout=30)
                    if r.returncode != 0:
                        return None
                    self.node_cache[key] = set(r.stdout.split()) if spec else set()
            except (OSError, subprocess.SubprocessError):
                return None
        return self.node_cache[key]

    def could_help(self, m, w, why):
        """Whether letting `m`'s idle job go could make room for `w`'s waiting job: on any node when `why` is "any",
        else when it runs on a node of `w`'s partition. When Slurm cannot say which nodes, it could (in doubt, more is
        let go: that costs only a reload). Never for a job of the same model."""
        if w.primary is m.primary:
            return False
        if why == "any":
            return True
        on = self.nodes(m.job["node"]) if m.job and m.job["state"] == "RUNNING" else set()
        place = self.place  # (where the place is a partition, the shared jobs run there, not in their job script's)
        part = self.nodes(place[1] if place and place[0] == "partition" else w.partition, partition=True)
        return on is None or part is None or bool(on & part)

    def read_rate(self, m, j):
        """The shared job's billing per second, as Slurm charges it (TRES billing=N), each time it starts."""
        job = j["id"]
        try:
            r = subprocess.run(["scontrol", "show", "job", "-o", job], capture_output=True, text=True, timeout=30)
            found = re.search(r"\bAllocTRES=(?:\S*?,)?billing=([0-9.]+)", r.stdout)
            if r.returncode != 0 or not found:
                raise OSError(r.stderr.strip() or "no billing in the job's TRES")
        except (OSError, subprocess.SubprocessError) as e:
            return log(f"{m.name}: cannot read job {job}'s billing ({e}); keeping {m.rate or 1}")
        with m.lock:
            m.rate, m.rate_job = float(found.group(1)), job

    def own_names(self):
        return {"yawn-own-" + slug(n) for n in self.models}

    def update_facts(self, full):
        """The facts about everyone (yawn_slurm.facts). From the settling role's file when one is set up (read again when it
        changes); else read here: all of them with full=True (every 12 polls), the users' own jobs at every poll. When they
        cannot be read, the ones read before stay (a request is not refused because Slurm or the settling role is slow)."""
        def use(f):
            self.facts = f
            self.preempts = {k: set(v) for k, v in f["preempts"].items()}
            self.fsterm = f["fsterm"]
            with self.own_lock:  # a user's own job that Slurm no longer lists has ended: its registration goes with it
                for k in [k for k, b in self.own.items() if b["job"] not in (f.get("own") or {})]:
                    log(f"own job: {k[0]}'s job {self.own.pop(k)['job']} for {k[1]} is no longer running")
            settled = f.get("settled") or {}
            why = settled.get("why")
            if why != self.settle_said:  # once per change: use is recorded but does not count in Slurm meanwhile
                self.settle_said = why
                log(("the settling role waits for Slurm's next priority cycle: " if settled.get("waiting") else
                     "the settling role did not settle at its last run: ") + why if why else "the settling role settles again")
        try:
            if self.facts_path:
                st = os.stat(self.facts_path)
                if self.facts is None or st.st_mtime_ns != self.facts_seen:
                    use(factsmod.read(self.facts_path))
                    self.facts_seen = st.st_mtime_ns
                limit = max(600, 60 * self.poll_s)
                if time.time() - self.facts["t"] > limit:  # still used: a stale order is better than refusing everyone
                    raise OSError(f"the facts in {self.facts_path} were read from Slurm more than {limit:g} s ago")
            elif full or self.facts is None:
                use(factsmod.collect(self.slurm_conf(), [m.partition for m in self.models.values()], self.own_names().__contains__))
            else:
                use(dict(self.facts, own=factsmod.own_jobs(self.own_names().__contains__)))
        except (OSError, ValueError, LookupError, TypeError, subprocess.SubprocessError) as e:
            if self.facts_err != str(e):  # once, not at every poll
                self.facts_err = str(e)
                log(f"who may use the models: {e}; keeping what was read before")
            return
        self.facts_err = None

    def ahead(self, a, b):
        """Whether Slurm would start a's job before b's (sort_job_queue2 in job_scheduler.c): a QoS that can preempt
        the other's first, then the higher priority, then the one that came first."""
        qa, qb = a.get("qos"), b.get("qos")
        if qa != qb:
            if qb in self.preempts.get(qa, ()):
                return True
            if qa in self.preempts.get(qb, ()):
                return False
        pa, pb = self.priority(a), self.priority(b)
        return pa > pb if pa != pb else (a["t"], a["seq"]) < (b["t"], b["seq"])

    def priority(self, w):
        """The terms of the priority that differ between the users' jobs of one shape: QoS and association (read when
        the request starts waiting), fair-share with the settled use (from the facts), and age (how long it waits)."""
        conf = {k.lower(): v for k, v in self.slurm_conf().items()}
        weight, max_age = float(conf.get("priorityweightage", "0") or 0), seconds(conf.get("prioritymaxage", "7-00:00:00"))
        waited = time.monotonic() - w["t"]
        return w.get("static", 0.0) + self.fsterm.get(w["user"], 0.0) + weight * (waited / max_age if waited < max_age else 1.0)

    def height(self, qos, partition=""):
        """How many of the users' lowest QoS in `partition` lie below `qos` in the longest chain of "can preempt" among
        them (factsmod.heights). Counted again when the facts are read again."""
        users = (self.facts or {}).get("users")
        known = getattr(self, "_heights", None)
        if not known or known[0] is not self.preempts or known[1] is not users:
            known = self._heights = (self.preempts, users, {})
        if partition not in known[2]:
            known[2][partition] = factsmod.heights(self.preempts, factsmod.lowest_qos(self.facts, partition))
        return known[2][partition].get(qos, 0) if qos else 0

    def number(self, w, partition=""):
        """The request's place in a shared server's order (vLLM's priority: smaller first), from what Slurm weighs of its
        user's job (`w` as for ahead) in the model's `partition`: the height of its QoS first (height), then its priority.
        The age term is written as the time it began waiting, counted from the gateway's start, so that any two requests
        keep the order ahead gives them at one moment, whenever each was numbered (Slurm's cap on age is not mirrored).
        All are negative: a number a server drops is 0, and goes last."""
        conf = {k.lower(): v for k, v in self.slurm_conf().items()}
        weight, max_age = float(conf.get("priorityweightage", "0") or 0), seconds(conf.get("prioritymaxage", "7-00:00:00"))
        since = w.get("t", self.started) - self.started
        key = w.get("static", 0.0) + self.fsterm.get(w.get("user"), 0.0) - (weight * since / max_age if max_age else 0.0)
        tier = max(0, 255 - min(255, self.height(w.get("qos"), partition)))
        return -2 ** 62 + tier * 2 ** 48 - max(-(2 ** 47 - 1), min(2 ** 47 - 1, round(key * 1000)))

    def refresh(self):
        """Every 12 polls: what is read from Slurm and remembered is asked again."""
        self.slurm_conf(again=True)
        self.update_facts(full=True)  # whether a user may use it is read again: an account taken away stops
        self.check_standby()
        self.node_cache = {}
        hl = self.halflife()
        if hl is not None and hl != self.meter.hl:  # known now (Slurm could not be asked at the start), or changed
            self.meter.set_halflife(hl)
            self.say_halflife(hl)

    def check_standby(self):
        """Whether Slurm's settings still keep the shared jobs behind everyone and take their GPUs back at once:
        the checks of --check that this rests on, read again, as the settings may change while the gateway runs (a QoS
        added that cannot preempt the shared one). While one fails, no shared job is started and an idle one is let go:
        in doubt, only the service is lost. When the settings cannot be read, what was known stays."""
        lost, said, chosen = [], [], {}
        if check_slurm(self.models, lambda ok, text: said.append(text) if not ok else None, lambda text: None, poll_s=self.poll_s,
                       facts=self.facts_path, standby=lost, place=self.place_name, chosen=chosen, time_min=self.time_min) is False:
            if not self.standby_unread:
                log(f"cannot read Slurm's settings to check that it takes the shared jobs' GPUs back at once ({said[-1] if said else ''});"
                    " what was known stays")
            self.standby_unread = True
            return
        self.standby_unread = False
        place = (chosen["kind"], chosen["name"]) if chosen else None
        if place != self.place and place:
            log(f"the shared jobs go to {place[0]} {place[1]}")
        self.place = place
        why = "; ".join(lost) or None
        if why != self.standby_why:
            log(f"Slurm would not take the shared jobs' GPUs back at once ({why}): no shared job is started, and an idle one"
                " is cancelled, until it would (--check says more)" if why else "Slurm's settings keep the shared jobs behind"
                " everyone again: shared jobs are started as before")
        self.standby_why = why

    @property
    def paused_why(self):
        """Why no request is sent to a shared model now, or None. While Slurm's settings would not take a shared job's
        GPU back at once (check_standby), while no place for the shared jobs is known, or while their use would count in
        nobody's priority (closed_why): in doubt, only the service is lost (a user's own job is not affected)."""
        if self.standby_why:
            return f"the cluster's settings would not let Slurm take its GPU back at once ({self.standby_why})"
        if not self.place:
            return "where its jobs go is not known yet (Slurm's settings are read at the start and every 12 polls)"
        return self.closed_why

    @property
    def closed_why(self):
        """Why use of the shared models would count in nobody's priority now, or None: then no request that does not say how
        long is sent to them, as such use would be an exception to the site's rules (users' own jobs still serve them)."""
        if not self.facts_path:
            return "no settling role is set up, so its use would count in nobody's priority"
        if self.facts is None:
            return "what the settling role wrote is not read yet"
        settled = self.facts.get("settled") or {}
        if not settled.get("t"):
            return "the settling role has not run yet, so its use would count in nobody's priority"
        if settled.get("stage") != "write":
            return ("the settling role shows the values it would write and writes none (its observe stage), so its use would"
                    " count in nobody's priority")
        if settled.get("reset"):
            return f"its use would not count in Slurm's priorities now, as the settling role could not settle ({settled.get('why')})"
        return None

    def yield_place(self):
        """The shared jobs' place may be open to others too, whose jobs and the shared ones do not preempt each other there
        (Slurm never preempts within one QoS, or one partition tier). So a running shared job is let go when a job of
        someone else that asks for GPUs waits in that place (Slurm's reason Resources, Priority, or for nodes) for a node
        it could use: in its partition (where the place is a QoS, one whose nodes the shared job runs on). For each such
        job, one shared job at a time: another only once the last one let go for it has left Slurm and it still waits.
        Read with one squeue at each poll, while a shared job runs, of every partition (-a: hidden ones and those this
        account may not use too); with others' jobs hidden from this account (PrivateData=jobs), none is seen, and the
        shared job's time limit bounds their wait."""
        place = self.place
        running = [x for m in self.models.values() for x in m.replicas()
                   if x.job and x.job["state"] in ("RUNNING", "CONFIGURING") and x.stopping != x.job["id"]]
        if not place or not running and not self.yielded:
            self.yielded = {}
            return
        me = pwd.getpwuid(os.getuid()).pw_name

        def run(args, timeout, env=None):
            r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=env)
            if r.returncode != 0:
                raise OSError(r.stderr.strip() or f"exit {r.returncode}")
            return r.stdout
        try:  # (a name or comment cannot add a job: factsmod.records; a job asks for GPUs per node, job, task or socket)
            rows = factsmod.records(["squeue", "-a", "-h", "-t", "PENDING"], "JobArrayId|UserName|QOS|Partition|tres-per-node|"
                                    "tres-per-job|tres-per-task|tres-per-socket|Reason", 60, run)
        except (OSError, subprocess.SubprocessError) as e:
            return log(f"squeue of the jobs waiting in {place[0]} {place[1]} failed ({e})")
        waiting = [f for f in rows if f[1] != me and f[8].startswith(ON_NODES) and any(GPUS.search(t) for t in f[4:8])
                   and (f[2] == place[1] if place[0] == "QoS" else place[1] in f[3].split(","))]
        self.yielded = {k: v for k, v in self.yielded.items() if k in {f[0] for f in waiting}}  # (those that no longer wait)
        stopping = {x.job["id"] for m in self.models.values() for x in m.replicas() if x.job and x.stopping == x.job["id"]}
        for f in waiting:
            if stopping & set(self.yielded.get(f[0], {}).values()):
                continue  # (the GPUs of the one let go for it are not free yet)
            where = [self.nodes(p, partition=True) for p in f[3].split(",") if p]
            for x in running:
                on = self.nodes(x.job["node"]) if x.job.get("node") else None
                job = x.job["id"]
                if (on is None or not where or None in where or on & set().union(*where)) and x.let_go(
                        f"job {f[0]} of another user waits for GPUs in {place[0]} {place[1]}, where the shared jobs do not"
                        " preempt it; no new one is asked for while it waits"):
                    self.yielded.setdefault(f[0], {})[x.name] = job
                    break

    def yielded_to(self, model):
        """Another user's job, waiting in the place, that a job of `model` was let go for (yield_place), or None."""
        return next((k for k, v in sorted(self.yielded.items()) if model in v), None)

    def poller(self):
        n = 0
        while True:
            try:
                self.poll_once()
                self.yield_place()
                jobs = [x for m in self.models.values() for x in m.replicas()]
                wanting = [(w, why) for w, why in ((x, x.waits_for_room()) for x in jobs) if why]
                for x in jobs:  # (short: the model's requests not sent yet that its serving jobs cannot take)
                    x.housekeeping(wanted=any(self.could_help(x, w, why) for w, why in wanting), short=x.primary.unmet()[0])
                for m in self.models.values():
                    m.resize_queue()
                    m.grow()
                n += 1
                if n % 6 == 0:
                    self.meter.save()
                if n % 12 == 1:
                    self.refresh()
            except Exception:  # noqa: BLE001
                log("poller: " + traceback.format_exc())
            time.sleep(self.poll_s)

    # ---- who ----
    def salt(self, user, client_salt=None):
        """The cache salt sent to a shared server for `user`: the same for all of that user's requests, different
        between users, not guessable by them. A salt the client sent keeps its effect, but only within that user."""
        msg = user.encode() + b"\0" + (client_salt.encode() if isinstance(client_salt, str) else b"")
        return hmac.new(self.salt_key, msg, hashlib.sha256).hexdigest()[:32]

    def read_keys(self):
        """The keys file as a dict. A missing file is an empty set; a file that cannot be read or parsed is an error."""
        try:
            st = os.stat(self.keys_path)
        except FileNotFoundError:
            return {}
        sig = (st.st_mtime_ns, st.st_size, st.st_ino)
        k = self.keys  # read once: the key socket's thread may set it back to None meanwhile
        if k and k[0] == sig:
            return k[1]
        with open(self.keys_path) as f:
            keys = json.load(f)
        if not isinstance(keys, dict):
            raise ValueError("not a JSON object")
        self.keys = (sig, keys)
        return keys

    def load_keys(self):
        try:
            return self.read_keys()
        except (OSError, ValueError) as e:
            k = self.keys
            if k:  # keep using the last good copy, and say so
                log(f"cannot read {self.keys_path} ({e}); using the keys read before")
                return k[1]
            raise KeysUnavailable(str(e)) from e

    def user(self, auth):
        if not auth or not auth.startswith("Bearer "):
            return None
        return self.load_keys().get(auth[7:].strip())

    def key_for(self, user, new=False):
        """The user's key (made on first ask). Called only for a user the kernel vouched for.
        If the keys file cannot be read right now, nothing is written: one bad read must not wipe everyone's keys."""
        with self.keys_lock:
            keys = dict(self.read_keys())  # raises on an unreadable or broken file
            mine = [k for k, u in keys.items() if u == user]
            if mine and not new:
                return mine[0]
            for k in mine:
                del keys[k]
            key = "yawn-" + secrets.token_hex(20)
            keys[key] = user
            write_private(self.keys_path, json.dumps(keys))
            self.keys = None
            return key

    def info(self, user):
        """What the user tools need: the user's key, where the gateway is, and the job scripts for their own jobs."""
        models = {n: {"sbatch": os.path.abspath(m.sbatch)} for n, m in self.models.items()}
        mark = secrets.token_hex(8)  # (a new one at every ask: llm-up asks once for each job it submits)
        return {"key": self.key_for(user), "url": self.url, "models": models, "job_mark": mark,
                "job_token": self.job_token(user, mark), "beat_s": self.beat_ttl_s / 4}

    def usage_of(self, user):
        """What `llm-key --usage` shows the user (only their own: the kernel says who asks): their recorded use of the shared
        models, in the unit of Slurm's usage, and when the settling role last made it count in Slurm's priority."""
        settled = (self.facts or {}).get("settled") or {}
        return {"user": user, "usage": round(self.meter.of(user), 3), "halflife_days": None if self.meter.hl is None else self.meter.hl / 86400,
                "settling": bool(self.facts_path), "settled": {k: settled.get(k) for k in ("t", "why", "waiting", "reset", "stage")},
                "closed": self.paused_why}

    @staticmethod
    def key_socket(path):
        """The Unix socket `llm-key` connects to. Opened before the gateway says it is listening, so a problem stops the start."""
        private_place(path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(path)
            os.chmod(path, 0o666)
            srv.listen(64)
        except OSError:
            srv.close()
            raise
        return srv

    def can_be_charged(self, user):
        """May this user use any of the models (could they run their own job in its partition)?"""
        return any(self.eligible(user, m) is not None for m in self.models.values())

    def eligible(self, user, m):
        """-> how Slurm would take this user's job in `m`'s partition sent without --account (from the facts: the
        association of their default account in this cluster, in its lowest QoS there, as {"qos", "factor"
        (its UsageFactor), "static" (the QoS and association terms of the priority)}); or None if that job could not run
        there. Raises OSError while the facts have not been read yet."""
        f = self.facts
        if f is None:
            raise OSError(f"who may use the models is not known yet ({self.facts_err or 'not read yet'})")
        return f["users"].get(user, {}).get(m.partition or "")

    def key_server(self, srv):
        """`llm-key` connects, the kernel says who it is, and that user's key is handed out."""

        def serve(c):
            try:
                c.settimeout(5)
                _pid, uid, _gid = struct.unpack("3i", c.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
                user = pwd.getpwuid(uid).pw_name
                cmd = c.recv(64).decode(errors="replace").strip()
                if cmd not in ("get", "new", "info", "usage"):  # e.g. a connect-and-close that checks whether a gateway runs here
                    return
                if cmd == "usage":  # (their own record alone: also for one whose association is gone)
                    c.sendall((json.dumps(self.usage_of(user)) + "\n").encode())
                    return
                try:
                    charged = self.can_be_charged(user)
                except OSError as e:
                    c.sendall(f"ERROR {e}; try again later\n".encode())
                    return
                if not charged:
                    c.sendall(f"ERROR {user} cannot run jobs in the models' partitions here (no Slurm association"
                              " that the partition lets in), so their use could not be charged to them\n".encode())
                    return
                out = json.dumps(self.info(user)) if cmd == "info" else self.key_for(user, new=(cmd == "new"))
                c.sendall((out + "\n").encode())
            except Exception as e:  # noqa: BLE001
                log(f"key request failed: {e}")
                try:
                    c.sendall(b"ERROR the gateway could not read or write its keys; tell the administrators\n")
                except OSError:
                    pass
            finally:
                c.close()

        while True:  # nothing may end this loop: the gateway would go on without handing out keys
            try:
                c, _ = srv.accept()
            except OSError as e:  # e.g. out of file descriptors
                log(f"key socket: {e}")
                time.sleep(1)
                continue
            try:
                threading.Thread(target=serve, args=(c,), daemon=True).start()
            except RuntimeError as e:  # cannot start a thread now
                log(f"key socket: {e}")
                c.close()
                time.sleep(1)

    # ---- where: workers register ----
    def register(self, auth, peer, d):
        """A worker says where its job serves a model. -> (reply, None) or (None, (http status, why)).

        The address is the one the registration came from, never one named in the request, so the gateway only
        ever connects to the machine that registered. The token decides whose job it is: the token given to the
        shared job at submission, or a user's job token (their own job, which then serves only them). For an own
        job, Slurm must also say that the job is that user's running own job for this model."""
        m = self.models.get(d.get("model"))
        token = auth[7:].strip() if auth and auth.startswith("Bearer ") else ""
        try:
            port, job = int(d.get("port")), str(d.get("job"))
            if not 0 < port < 65536 or not isinstance(d.get("secret"), str):
                raise ValueError
        except (TypeError, ValueError):
            return None, (400, "port and secret are required")
        if not m or not token:
            return None, (400 if token else 401, "unknown model" if token else "missing token")
        now = time.monotonic()
        b = {"job": job, "host": peer, "port": port, "secret": d["secret"], "beat": now, "ready": bool(d.get("ready", True))}
        if token.startswith("shared-"):
            x = self.shared_job(m, job, token)
            if x is None:  # e.g. the gateway restarted and squeue has not been read yet: try again later
                return None, (503 if not m.job else 403, f"job {job} is not this model's job as Slurm lists it now")
            if not x:
                return None, (401, "unknown token")
            seats = d.get("seats")  # how many sequences its server runs at once (the worker read its command)
            if not (isinstance(seats, int) and not isinstance(seats, bool) and 0 < seats <= 10 ** 6):
                return None, (400, "the worker did not say how many requests its server runs at once (seats)")
            b["seats"] = seats
            with x.lock:
                if x.stopping != job:  # being cancelled: the gateway's scancel stops it
                    x.set_backend(b)
            m.resize_queue()
            return {}, None
        name = "yawn-own-" + slug(m.name)
        seen = ((self.facts or {}).get("own") or {}).get(job)
        who = self.job_token_user(token)
        if not who:
            user = self.old_job_token_user(token)
            if not user:
                return None, (401, "unknown token")
            if seen is None:
                return None, (503, f"job {job} is not among the running jobs read from Slurm yet")
            with self.marks_lock:
                recorded = job in self.job_marks  # (a job registered with a mark is none from before marks, whatever its comment)
            if seen[:2] == [user, name] and not (seen[2:] or [""])[0] and not recorded:  # a job llm-up started before marks
                with self.own_lock:  # (no comment): its token would serve all of its user's jobs, so none is taken
                    self.own_old[(user, m.name)] = job
                return None, (403, OLD_OWN.format(job=job, model=m.name))
            return None, (403, f"job {job} is not a job this token serves")
        user, mark = who
        with self.own_lock:
            old = self.own.get((user, m.name))
        if not old or old["job"] != job or old.get("mark") != mark:  # (a beat of the job as registered needs no more)
            if seen is None:  # not read yet (the facts are read at every poll, or by the settling role): the worker tries again
                return None, (503, f"job {job} is not among the running jobs read from Slurm yet")
            with self.marks_lock:  # (checked, bound and written at once: two registrations do not both bind)
                rec = self.job_marks.get(job)  # (mark, user) the job id was recorded with
                if rec and rec[1] != seen[0]:  # Slurm gave the id out again, to another user: that record is another job's
                    rec = None
                bound = (self.marks.get(mark), rec and rec[0])
                # the job's comment is read once, when its mark first registers; from then on the mark serves that job
                # alone, and the job that mark alone, whatever comment anyone sets later. (An id Slurm gives out again to the
                # same user is taken for the job recorded, and refused once with another mark: its user starts it again)
                ok = seen[:2] == [user, name] and (bound == (job, mark) or bound == (None, None) and (seen[2:] or [""])[0] == mark)
                if ok and (bound == (None, None) or (mark, job) in self.unsynced):
                    self.marks[mark], self.job_marks[job] = job, (mark, user)  # (bound in memory first: until its line is
                    self.unsynced.add((mark, job))  # written, nothing else binds either, and no registration is taken)
                    try:
                        self.write_mark(mark, job, user)
                    except OSError as e:
                        log(f"own job: cannot record that job {job} is the one of its mark ({e}); it is not taken until it is")
                        return None, (503, "the gateway cannot record this job now")
                    self.unsynced.discard((mark, job))
            if not ok:
                log(f"own job refused: {user} named job {job} for {m.name}, but it is {seen[0]}'s job {seen[1]}"
                    + ("" if seen[:2] != [user, name] else " registered with another mark, or its mark registered another job"
                       " (or Slurm gave its id out again)"))
                return None, (403, f"job {job} is not the running job of {user} named {name} that this token was made for"
                              + (" (if Slurm gave out its id before, start it again)" if bound[1] and not bound[0] else ""))
        with self.own_lock:
            old = self.own.get((user, m.name))
            if not old or old["job"] != job:
                log(f"own job: {user} serves {m.name} from job {job} at {peer}:{port}")
            self.own[(user, m.name)] = dict(b, mark=mark)
        return {}, None

    def unregister(self, auth, d):
        m = self.models.get(d.get("model"))
        token = auth[7:].strip() if auth and auth.startswith("Bearer ") else ""
        if not m or not token:
            return
        job = str(d.get("job"))
        if token.startswith("shared-"):
            if not self.shared_job(m, job, token):
                return
            if d.get("unusable"):  # its worker will not start the server: none is started again until the script changes
                why, fp = str(d.get("why") or "")[:300], None
                for x in m.replicas():
                    with x.lock:
                        sub = x.submitted if x.submitted and x.submitted["job"] == job else None
                        if sub or x.job and x.job["id"] == job:
                            x.said_unusable = job  # (its end is no failure: state, Gateway.poll_once)
                            fp = fp or (sub or {}).get("fp")
                with m.lock:  # the job script as that job was submitted with (changed since: a new job is tried)
                    m.unusable = (why, fp or fingerprint(m.sbatch))
                log(f"{m.name}: job {job} cannot be shared ({why}); no job of it is started until its job script changes")
            for x in m.replicas():
                with x.lock:
                    if x.backend and x.backend["job"] == job:
                        x.backend = None
                    if d.get("why") == "stopped by Slurm" and (x.submitted and x.submitted["job"] == job or x.job and x.job["id"] == job):
                        x.slurm_stopped = job
            if d.get("why") == "stopped by Slurm":
                self.meter.cut(job)  # Slurm counts the job's usage only to now (its end_time): so do its requests
            m.resize_queue()
            return
        who = self.job_token_user(token)
        if who:
            self.drop_own(who[0], m.name, job, who[1])

    def shared_token(self, model, mark=""):
        """What a shared job of `model` proves itself with: from the gateway's secret and the job's own mark (its
        --comment), so that a token seen on the network serves no other job, and a restarted gateway knows the token
        of a job still running (its mark is in squeue). A job without a mark (from before marks) has the model's."""
        with self.own_lock:
            if self.job_secret is None:
                self.job_secret = self.secret(self.job_secret_path)
        tail = b"\0" + mark.encode() if mark else b""
        return "shared-" + hmac.new(self.job_secret, b"shared\0" + model.encode() + tail, hashlib.sha256).hexdigest()[:40]

    def shared_job(self, m, job, token):
        """-> the job of `m` (first or extra) whose id is `job`, if `token` is its own token; False if `job` is one of
        its jobs but the token is not; None if `job` is none of them (called without the models' locks)."""
        for x in m.replicas():
            with x.lock:
                marks = {x.job["id"]: x.job.get("mark", "")} if x.job else {}
                if x.submitted:
                    marks[x.submitted["job"]] = x.submitted["mark"]
            if job in marks:
                return x if hmac.compare_digest(self.shared_token(m.name, marks[job]).encode(), token.encode()) else False
        return None

    def read_marks(self):
        """-> ({mark: job}, {job: (mark, user)}) of the own jobs registered so far, kept in marks_path: one line
        "MARK JOB USER" for each (a user's name may hold blanks), appended when the job first registers (write_mark); for a
        job id Slurm gave out again, the last line counts. A line the same as one before it is left out (written again
        after a write that may have failed), and so is a line cut short as it was written (that registration was never
        answered); any other line it cannot read stops the start: going on without it, the token of an own job that ran
        before could serve another job of its user whose comment is set to its mark."""
        marks, jobs = {}, {}
        try:
            with open(self.marks_path, newline="\n") as lines:
                for i, line in enumerate(lines):
                    if not line.endswith("\n"):  # (a line cut short: the last)
                        break
                    self.mark_line(marks, jobs, i, line[:-1])
        except FileNotFoundError:
            return {}, {}
        except (OSError, UnicodeDecodeError) as e:
            raise SystemExit(f"{self.marks_path} cannot be read ({e}). It records which own job each token of llm-up was first"
                             " used for; restore it")
        return marks, jobs

    def mark_line(self, marks, jobs, i, line):
        """Read line `i` (0 first) of marks_path into `marks` and `jobs` (read_marks)."""
        f = line.split(" ", 2)
        if len(f) == 3 and marks.get(f[0]) == f[1]:  # a line written again (a mark holds its user: its token says)
            return
        if len(f) != 3 or not re.fullmatch(r"[0-9a-f]{16}", f[0]) or not f[1] or not f[2] or f[0] in marks:
            raise SystemExit(f"{self.marks_path}: line {i + 1} is not the form this gateway writes. It records which own"
                             " job each token of llm-up was first used for: correct or remove that line (moving the whole"
                             " file away would let a token read from an own job that ran before serve another job of its"
                             " user whose comment is set to its mark)")
        marks[f[0]], jobs[f[1]] = f[1], (f[0], f[2])

    def write_mark(self, mark, job, user):
        """Append that `mark` is `job`'s (of `user`) to marks_path, the whole line, on disk (called with marks_lock held, not
        own_lock: requests do not wait for the disk). If that fails, the file is cut back to what it was, so that the
        next registration of the job writes the line again whole, and the error is raised."""
        line, new = f"{mark} {job} {user}\n".encode(), not os.path.exists(self.marks_path)
        fd = os.open(self.marks_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            size = os.fstat(fd).st_size
            try:
                while line:
                    n = os.write(fd, line)
                    if n <= 0:
                        raise OSError(errno.ENOSPC, "nothing written")
                    line = line[n:]
                os.fsync(fd)
            except OSError:
                try:
                    os.ftruncate(fd, size)
                except OSError:
                    pass
                raise
        finally:
            os.close(fd)
        if new:
            d = os.open(".", os.O_RDONLY)
            try:
                os.fsync(d)
            except OSError as e:  # (a filesystem that does not sync a directory)
                if e.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
                    raise
            finally:
                os.close(d)

    def clear_leftovers(self):
        """At the start, before anything is written: remove the temporary files write_private left behind when the gateway
        was killed while it wrote, and a line of the record of marks cut short as it was written (read_marks leaves it
        out; the next line appended would join it)."""
        for name in (self.keys_path, Meter.PATH, self.job_secret_path):
            for f in glob.glob(glob.escape(name) + ".*.tmp") + glob.glob(glob.escape(name) + ".tmp"):
                try:
                    os.remove(f)
                except OSError:
                    pass
        try:
            with open(self.marks_path, "rb+") as f:
                data = f.read()
                if data and not data.endswith(b"\n"):
                    f.truncate(data.rfind(b"\n") + 1)
                    os.fsync(f.fileno())
        except FileNotFoundError:
            pass
        except OSError as e:  # (the next line written would join the one cut short, and the next start would stop on it)
            log(f"cannot cut the line of {self.marks_path} cut short as it was written ({e}): remove it by hand")

    def job_token(self, user, mark):
        """What one own job of `user` proves itself with: from the gateway's secret, the user, and a mark llm-up gives that
        job as its --comment (Slurm shows it), as a shared job's. A token read from one job's environment serves no other
        job, and none once that job ends; it is not tied to the user's key (a new key leaves running jobs alone), and is
        handed out only over the key socket."""
        with self.own_lock:
            if self.job_secret is None:
                self.job_secret = self.secret(self.job_secret_path)
        mac = hmac.new(self.job_secret, b"own\0" + user.encode() + b"\0" + mark.encode(), hashlib.sha256).hexdigest()[:40]
        return f"job-{user}-{mark}-{mac}"

    def job_token_user(self, token):
        """-> (user, mark) if `token` is an own job's token, else None."""
        parts = token[4:].rsplit("-", 2) if token.startswith("job-") else []
        if len(parts) != 3 or not re.fullmatch(r"[0-9a-f]{16}", parts[1]):
            return None
        return (parts[0], parts[1]) if hmac.compare_digest(self.job_token(parts[0], parts[1]).encode(), token.encode()) else None

    def old_job_token_user(self, token):
        """The user of an own job's token as the gateway made them before marks (one a user, for all their jobs), or None."""
        user = token[4:].rsplit("-", 1)[0] if token.startswith("job-") else ""
        with self.own_lock:
            if self.job_secret is None:
                self.job_secret = self.secret(self.job_secret_path)
        old = "job-" + user + "-" + hmac.new(self.job_secret, user.encode(), hashlib.sha256).hexdigest()[:40]
        return user if user and hmac.compare_digest(old.encode(), token.encode()) else None

    def drop_own(self, user, model, job, mark):
        """The worker of the user's own job says it ends: its registration goes, if it is that job's with that mark."""
        with self.own_lock:
            b = self.own.get((user, model))
            if b and b["job"] == job and b.get("mark") == mark:
                del self.own[(user, model)]
                log(f"own job gone: {user} {model} job {job}")

    def own_backend(self, user, model):
        """-> (backend, None) if the user's own job serves them now; (None, job) if it does not answer now (its beats are
        late, its server is not ready, a request to it failed) or has not registered yet while Slurm runs it (its server
        loads): it is theirs and paid for while it runs, so their requests are not booked on the shared model meanwhile
        (in doubt, only the service is lost); (None, None) if they have none. A registration goes when its worker says
        the job ends, or when Slurm no longer runs the job (update_facts)."""
        with self.own_lock:
            b = self.own.get((user, model))
        if b:
            return (b, None) if b["ready"] and time.monotonic() - b["beat"] <= self.beat_ttl_s else (None, b["job"])
        name = "yawn-own-" + slug(model)
        return None, next((j for j, v in ((self.facts or {}).get("own") or {}).items() if v[:2] == [user, name]), None)

    def own_registered(self, user, model):
        with self.own_lock:
            return (user, model) in self.own

    def own_unready(self, user, model, job):
        """A request to the user's own job failed: not used until its worker says it is ready again."""
        with self.own_lock:
            b = self.own.get((user, model))
            if b and b["job"] == job:
                self.own[(user, model)] = dict(b, ready=False)

    def record(self, **rec):
        rec = {"t": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), **rec}
        with self.ledger_lock, open(self.ledger_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def make_handler(gw):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # one request per connection; the body ends when the connection closes
        timeout = gw.client_timeout_s  # applies to every read and write on the client's socket

        def log_message(self, fmt, *a):
            pass

        def send_json(self, code, obj, headers=None):
            body = json.dumps(obj, ensure_ascii=False).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
            except OSError:  # the client is gone; nothing to tell
                pass

        def error(self, code, kind, message, headers=None):
            self.send_json(code, {"error": {"message": message, "type": kind, "code": kind}}, headers)

        def client_gone(self):
            """Has the client closed its side? (It sends nothing after its request, so readable means closed: a client that
            closes only its sending side looks gone too.) poll, not select: select fails on a descriptor above 1023."""
            try:
                p = select.poll()
                p.register(self.connection, select.POLLIN | select.POLLHUP | select.POLLERR)
                ev = p.poll(0)
                if not ev:
                    return False
                return bool(ev[0][1] & (select.POLLHUP | select.POLLERR)) or self.connection.recv(1, socket.MSG_PEEK) == b""
            except (OSError, ValueError):
                return True

        def who(self, any_model=True):
            """-> user, or None after an error reply has been sent."""
            try:
                user = gw.user(self.headers.get("Authorization"))
            except KeysUnavailable as e:
                log(f"keys unavailable: {e}")
                self.error(503, "gateway_error", "The gateway cannot read its keys right now. Try again later.",
                           {"Retry-After": "30"})
                return None
            if not user:
                self.error(401, "invalid_api_key", "Unknown or missing API key. Get yours with: llm-key")
                return None
            if not any_model:  # the caller asks about the one model the request is for
                return user
            try:  # every request, not only when the key was made: an account taken away stops here
                ok = gw.can_be_charged(user)
            except OSError as e:
                log(str(e))
                self.error(503, "gateway_error", "The gateway cannot ask Slurm about you right now. Try again later.",
                           {"Retry-After": "30"})
                return None
            if not ok:
                self.error(403, "no_slurm_account", f"{user} cannot run jobs in the models' partitions here, so the use"
                           " could not be charged. Ask the administrators for an account.")
                return None
            return user

        def read_json(self, limit=None):
            """-> the request body as a dict, or None after an error reply has been sent."""
            limit = gw.max_body if limit is None else limit
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or self.headers.get("Transfer-Encoding"):
                return self.error(400, "invalid_request", "Send the body with a Content-Length.")
            if n > limit:
                return self.error(413, "request_too_large", "The request body is larger than " + (
                    f"{json.dumps(gw.max_body_mb)} MB." if limit == gw.max_body else f"{limit} bytes."))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, OSError):
                return self.error(400, "invalid_json", "The request body is not JSON.")
            if not isinstance(body, dict):
                return self.error(400, "invalid_json", "The request body must be a JSON object.")
            return body

        def client_slot(self):
            """A client's request may use the connections the workers' reserve leaves (Gateway.reserved): -> True, or
            False after a quick 503."""
            if gw.client_slots.acquire(blocking=False):
                return True
            self.error(503, "too_many_connections", "The gateway is handling too many connections. Try again shortly.",
                       {"Retry-After": "5"})
            return False

        def do_GET(self):
            if not self.client_slot():
                return
            try:
                if self.path.rstrip("/") == "/v1/models":
                    if not self.who():
                        return
                    data = [{"id": n, "object": "model", "owned_by": "yawn"} for n in gw.models]
                    return self.send_json(200, {"object": "list", "data": data})
                return self.error(404, "not_found", "Not found.")
            finally:
                gw.client_slots.release()

        def do_POST(self):
            worker = self.path.split("?", 1)[0] in ("/gw/register", "/gw/unregister")
            if not worker and not self.client_slot():
                return
            try:
                self.handle_post()
            except Exception:  # noqa: BLE001  never leave a client without an answer
                log("request failed: " + traceback.format_exc())
                self.error(500, "gateway_error", "The gateway hit an internal error. Please tell the administrators.")
            finally:
                if not worker:
                    gw.client_slots.release()

        def handle_post(self):
            t0 = time.monotonic()
            path = self.path.split("?", 1)[0]
            auth = self.headers.get("Authorization")
            if path in ("/gw/register", "/gw/unregister"):  # workers: their own tokens, not user keys
                if not (auth or "").startswith("Bearer "):
                    return self.error(401, "bad_registration", "missing token")
                body = self.read_json(limit=4096)  # (a registration is a few fields: nobody makes it hold more memory)
                if body is None:
                    return
                if path == "/gw/unregister":
                    gw.unregister(auth, body)
                    return self.send_json(200, {})
                out, err = gw.register(auth, self.client_address[0], body)
                return self.send_json(200, out) if out is not None else self.error(err[0], "bad_registration", err[1])
            user = self.who(any_model=False)
            if not user:
                return
            body = self.read_json()
            if body is None:
                return
            if path not in PATHS:  # only the model API is passed on, nothing else the server may have
                return self.error(404, "not_found", f"Not found: {path}")
            fault = body_fault(path, body)
            if fault:
                return self.error(400, "invalid_request", f"{fault}: the server would read it as another value than the gateway"
                                  " counts.")
            name = body.get("model")
            m = gw.models.get(name) if isinstance(name, str) else None
            if not m:
                return self.error(404, "model_not_found", f"Unknown model {name!r}. See GET /v1/models.")
            try:
                lowest = gw.eligible(user, m)
            except OSError as e:
                log(str(e))
                return self.error(503, "gateway_error", "The gateway cannot ask Slurm about you right now. Try again later.",
                                  {"Retry-After": "30"})
            if lowest is None:
                return self.error(403, "no_slurm_account", f"{user} cannot run jobs in the partition of {name}, so the use"
                                  " could not be charged.")
            k = places(path, body)  # how many of a server's places it takes
            st = None
            counted = [False]  # is this request counted in m.active, as one for the model not sent yet?

            def count(on):
                if counted[0] != on:
                    with m.lock:
                        m.active += 1 if on else -1
                        m.active_places[k] = m.active_places.get(k, 0) + (1 if on else -1)
                        if not m.active_places[k]:
                            del m.active_places[k]
                    counted[0] = on
            try:
                for _attempt in range(3):  # a backend that vanishes before its first byte is retried without the client noticing
                    ta = time.monotonic()
                    # A caller with their own job for this model is served by it: they hold it and pay for it, so their
                    # requests neither wait behind others on the shared model nor are booked a second time.
                    own, late = gw.own_backend(user, name)
                    th = time.monotonic()
                    while late and not gw.own_registered(user, name) and time.monotonic() - th < gw.hold_loading_s \
                            and gw.own_old.get((user, name)) != late:
                        if self.client_gone():  # (their own job starts: held while it loads, as the shared one would be)
                            return gw.record(user=user, model=name, path=path, status="client_gone", http=None,
                                             s=round(time.monotonic() - t0, 1))
                        time.sleep(1)
                        own, late = gw.own_backend(user, name)
                    if late and gw.own_old.get((user, name)) == late:  # (its token is of the form before marks: refused)
                        count(False)
                        gw.record(user=user, model=name, path=path, status="own_not_answering", http=BUSY, backend="own",
                                  s=round(time.monotonic() - t0, 1))
                        return self.error(BUSY, "own_job_not_answering", "Your own " + OLD_OWN.format(job=late, model=name)
                                          + ".", NO_RETRY)
                    if late:
                        count(False)
                        starting = not gw.own_registered(user, name)
                        gw.record(user=user, model=name, path=path, status="own_starting" if starting else "own_not_answering",
                                  http=BUSY, backend="own", s=round(time.monotonic() - t0, 1))
                        return self.error(BUSY, "own_job_starting" if starting else "own_job_not_answering",
                                          f"Your own job {late} for {name} " + ("is starting (its model loads)." if starting else
                                          "does not answer now.") + " It is yours while it runs (and charged to you), so your"
                                          " requests are not sent to the shared model meanwhile. Try again shortly, or stop it:"
                                          f" llm-up {name} --stop. If it has ended, the gateway learns so from Slurm; if that"
                                          " takes long, tell the administrators.", {"Retry-After": "10"})
                    if own:
                        count(False)
                        res = self.forward(user, m, path, own, body, t0, None, own=True, places=k)
                        if res != "retry":
                            return
                        time.sleep(1)
                        continue
                    count(True)  # for the model from here: held, waiting for a slot, or about to be tried again
                    # when: keep the request open while the model loads; say why only if Slurm keeps the job waiting.
                    st = m.status()
                    def holdable(st):  # a reply now would be no truer: the job is just starting, or the model loads
                        if st[0] in ("starting", "loading", "restarting"):
                            return True
                        return st[0] == "queued" and st[2] is not None and (m.fresh(st[2]) or st[2]["reason"] in ("submitted", "None", ""))
                    waits, got = holdable(st) or st[0] == "ready", None  # it is held here, or waits for a slot
                    if waits:
                        with gw.waiting_lock:  # one user must not fill the gateway's connections
                            full = gw.waiting.get(user, 0) >= gw.max_waiting
                            if not full:
                                gw.waiting[user] = gw.waiting.get(user, 0) + 1
                        if full:
                            gw.record(user=user, model=name, path=path, status="too_many_waiting", http=429,
                                      s=round(time.monotonic() - t0, 1))
                            return self.error(429, "too_many_requests", "You already have many requests waiting. Wait for"
                                              " some to finish.", {"Retry-After": "10"})
                    try:
                        while holdable(st) and not own:
                            limit = gw.hold_loading_s if st[0] in ("loading", "restarting") else gw.hold_s
                            if time.monotonic() - ta >= limit:
                                break
                            if self.client_gone():
                                return gw.record(user=user, model=name, path=path, status="client_gone", http=None,
                                                 s=round(time.monotonic() - t0, 1))
                            time.sleep(1)
                            was, st = st[0], m.status()
                            if st[0] != was:  # each state gets its own patience (e.g. stopping -> starting -> queued -> loading)
                                ta = time.monotonic()
                            own = gw.own_backend(user, name)[0]
                        if st[0] == "ready" and not own:
                            # order: wait here for a slot; the request Slurm would start first goes next
                            got = m.queue.acquire(user, gw.queue_wait_s, self.client_gone, job=dict(lowest, t=t0, places=k))
                    finally:
                        if waits:
                            with gw.waiting_lock:
                                gw.waiting[user] -= 1
                    if got == "ok" and self.client_gone():  # left just as its turn came
                        m.queue.release(placed=False)
                        got = "gone"
                    if got and got != "ok":
                        gw.record(user=user, model=name, path=path, http=None if got == "gone" else BUSY,
                                  status="client_gone" if got == "gone" else "queue_timeout", s=round(time.monotonic() - t0, 1))
                        if got == "gone":
                            return
                        return self.error(BUSY, "queue_timeout", "Too many requests are waiting for this model."
                                          " Try again later." + NEXT_STEP.format(model=name), {"Retry-After": "60"})
                    if got:  # a slot: the user's own job may have become ready while this request waited for it
                        own = gw.own_backend(user, name)[0]
                    if own:  # their own job became ready while this request waited: theirs and paid for, so it goes there
                        if got:
                            m.queue.release(placed=False)
                        count(False)
                        res = self.forward(user, m, path, own, body, t0, None, own=True, places=k)
                    elif got:
                        res, x = "retry", None
                        try:
                            rid = next(gw.rid)
                            want = dict(lowest, t=t0, user=user, places=k)  # (paid as the user's own job in their lowest QoS)
                            x, b = m.take(want, rid)  # of the model's jobs with room, the least taken; counted and booked there
                            if x:  # (none: look again)
                                count(False)  # sent: from here it counts for that job
                                try:
                                    res = self.forward(user, x, path, b, body, t0, rid, number=want["number"], places=k)
                                finally:
                                    gw.meter.end(rid)
                                    x.end(rid)
                        finally:
                            m.queue.release(placed=x is not None)
                        if res == "retry":
                            count(True)  # to be tried again: for the model again
                    else:
                        break
                    if res != "retry":
                        return
                    time.sleep(1)
            finally:
                count(False)
            if st is None:  # every attempt went to the caller's own job, which kept failing
                st = m.status()
            kind, wait = (st[0], max(1, min(60, st[1]))) if st[0] != "ready" else ("restarting", 30)
            job = st[2] if st[0] != "ready" else st[1]
            gw.record(user=user, model=name, path=path, status=kind, http=BUSY,
                      job=job and job["id"] or None, s=round(time.monotonic() - t0, 1))
            hint = NEXT_STEP.format(model=name) if kind in ("queued", "starting", "failed", "held", "waiting", "paused", "unusable") else ""
            return self.error(BUSY, "model_" + kind,
                              DEFAULT_MSG[kind].format(s=st[1] if st[0] != "ready" else 30, at=expected(job),
                                                  reason=job["reason"] if job else "") + hint,
                              {"Retry-After": str(wait), **(NO_RETRY if kind in ("unusable", "held") else {})})

        def part_ends(self, m, rid, line, ended, places):
            """A line of a streamed answer of several parts: each part whose finish_reason comes in it (once a part) has
            ended, and its place in the copy of the server's places goes to the next waiting part (Meter.part_ended).
            A line that is not such JSON is passed on as it is."""
            try:
                choices = json.loads(line[6:]).get("choices") or []
                done = [c["index"] for c in choices if c.get("finish_reason") is not None and isinstance(c.get("index"), int)]
            except (ValueError, AttributeError, TypeError, KeyError):
                return
            for i in done:
                if i not in ended and len(ended) < places:
                    ended.add(i)
                    gw.meter.part_ended(rid)
                    m.primary.resize_queue()  # (a place freed: a waiting request may now go beyond the seats)

        def forward(self, user, m, path, b, body, t0, rid, own=False, number=None, places=1):
            """Send the request to the worker at `b`. Returns "retry" if nothing was sent back and trying again makes sense.

            Errors on the client's side (it hung up) and on the server's side (the model went away) are kept apart:
            only the second stops the gateway from using that worker until it registers again. A client that leaves
            while its request is at the server has the request cut there too (the server stops what it does for it).
            """
            stream = body.get("stream") is True and not path.endswith("/embeddings")  # (an embedding is never streamed)
            send = dict(body)
            if not own:  # vLLM reuses computed prefixes; timing would tell one user what another sent
                send["cache_salt"] = gw.salt(user, body.get("cache_salt"))
                if number is not None:  # its place in the server's order is the gateway's, not the client's
                    send["priority"] = number
            data = json.dumps(send).encode()
            drop = HOP | {"expect", "accept-encoding"} | (set() if own else OWN_ORDER)
            hdr = {k: v for k, v in self.headers.items() if k.lower() not in drop}
            hdr["Content-Length"] = str(len(data))
            hdr["Authorization"] = "Bearer " + b["secret"]  # the worker only answers the gateway
            status, code, retry = "ok", 0, False
            client = [True]  # still there?
            cut, read = threading.Event(), threading.Event()  # (the client left and the request was cut; the answer is read)
            first = [None]  # when the answer's first line came
            delivered = [False]  # all of the answer reached the client (then nothing after it changes how it ended)

            def watch(raw):  # while the answer is awaited and read: a client that leaves has its request cut at the worker
                while not read.wait(0.5):
                    if self.client_gone():
                        cut.set()
                        try:
                            raw.shutdown(socket.SHUT_RDWR)  # (close() would not wake the reader, nor end the connection)
                        except OSError:
                            pass
                        return

            def out(buf, flush=False):
                if client[0]:
                    try:
                        self.wfile.write(buf)
                        if flush:
                            self.wfile.flush()
                    except OSError:
                        client[0] = False
                return client[0]

            c = None
            try:
                c = HTTPConnection(b["host"], b["port"], timeout=gw.backend_timeout_s)
                c.request("POST", path, body=data, headers=hdr)
                threading.Thread(target=watch, args=(c.sock,), daemon=True).start()  # (the socket, before the answer takes it)
                r = c.getresponse()
                first[0] = time.monotonic()
                if r.status == 502:  # the worker is there but its model server is not: same as a vanished backend
                    raise HTTPException("the worker says its model server is not answering")
                code = r.status
                try:
                    self.send_response(r.status)
                    for k, v in r.getheaders():
                        if k.lower() not in HOP and k.lower() not in ("date", "server"):  # the gateway sends its own
                            self.send_header(k, v)
                    self.end_headers()
                except OSError:
                    client[0] = False
                if stream and r.status == 200:
                    first[0], last, ended = None, False, set()
                    while client[0] and not delivered[0]:
                        line = r.readline()
                        if not line:
                            break
                        first[0] = first[0] or time.monotonic()
                        if places > 1 and rid is not None and line.startswith(b"data: {"):  # each part's end, as it comes
                            self.part_ends(m, rid, line, ended, places)
                        sent_ok = out(line, flush=line in (b"\n", b"\r\n"))
                        if line.strip() == b"data: [DONE]" and sent_ok:
                            last = True
                        elif last and sent_ok and line in (b"\n", b"\r\n"):  # (the blank line that ends that event)
                            delivered[0] = True
                            read.set()  # all of it reached the client: it may go now (ok wins over a leaving client)
                    if last and client[0]:
                        delivered[0] = True
                    if delivered[0]:
                        pass
                    elif not client[0] or cut.is_set():
                        status = "client_gone"
                    else:  # the stream ended without its last line: the model went away
                        status = "interrupted"
                        out(b"data: " + json.dumps(INTERRUPTED).encode() + b"\n\n")
                else:
                    delivered[0] = sent_ok = out(r.read())
                    read.set()
                    status = "client_gone" if not sent_ok else "ok" if r.status == 200 else f"backend_{r.status}"
            except socket.timeout:  # the model is there but too slow: do not send the same work again
                status = "backend_timeout"
                log(f"{m.name}: no answer from job {b['job']} within {gw.backend_timeout_s}s")
                if code and stream:
                    out(b"data: " + json.dumps(INTERRUPTED).encode() + b"\n\n")
            except (OSError, ValueError, HTTPException) as e:  # the server's side: client writes never raise
                if delivered[0]:
                    pass
                elif cut.is_set():  # the gateway cut it, as the client left: not the server's failure
                    status, client[0] = "client_gone", False
                else:
                    status, retry = "interrupted", True
                    log(f"{m.name}: forwarding to job {b['job']} failed: {e}")
                    if code and stream:
                        out(b"data: " + json.dumps(INTERRUPTED).encode() + b"\n\n")
            finally:
                read.set()
                if c:
                    c.close()  # if the client left mid-answer, this tells the server to stop generating
            if status == "interrupted":  # do not use this worker until it registers again
                if own:
                    gw.own_unready(user, m.name, b["job"])  # (theirs while it runs: their requests stay off the shared model)
                else:
                    m.drop_backend(b["job"])
            billed = gw.meter.end(rid) if rid is not None else None
            if code == 0:  # nothing reached the client
                status = "retried" if retry else status
            gw.record(user=user, model=m.name, path=path, status=status, http=code or None,
                      backend="own" if own else "shared", billed=None if billed is None else round(billed, 3),
                      job=b["job"], stream=stream, seats=places, first_s=None if first[0] is None else round(first[0] - t0, 1),
                      s=round(time.monotonic() - t0, 1))
            if code == 0 and client[0]:
                if retry:
                    return "retry"
                self.error(504, "model_timeout", "The model did not answer in time.", NO_RETRY)
            return "done"

    return H


class Capped:
    """At most N connections at a time; the next one gets a short 503 instead of a thread."""

    daemon_threads = True
    request_queue_size = 128  # the default backlog of 5 resets connections when many requests arrive at once
    slots = None

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try:
                body = json.dumps({"error": {"message": "The gateway is handling too many connections. Try again shortly.",
                                             "type": "too_many_connections", "code": "too_many_connections"}}).encode()
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 5\r\n"
                                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class TCPServer(Capped, ThreadingHTTPServer):
    pass


def check(cfg, gw):
    """--check: say what the gateway would do with this config, and what is missing. Changes nothing."""
    bad = 0

    def say(ok, text):
        nonlocal bad
        bad += not ok
        print(("ok    " if ok else "ERROR ") + text)

    def note(text):
        print("note  " + text)

    def place(path):  # -> None if a socket may live there, else why not
        path = os.path.expanduser(path)
        try:
            if len(os.fsencode(path)) > 107:  # sun_path holds 108 bytes with the closing zero
                return f"the path is {len(os.fsencode(path))} bytes long; a Unix socket path can have at most 107"
            private_place(path, remove=False)
        except SystemExit as e:
            return str(e)
        except (OSError, ValueError) as e:  # e.g. a path that cannot be encoded
            return f"cannot use this path ({e})"
        if not os.access(os.path.dirname(os.path.abspath(path)), os.W_OK | os.X_OK):
            return "this account cannot create a file in its directory"

    host, port = gw.listen.rsplit(":", 1)
    why = None
    with socket.socket(socket.AF_INET) as s:  # as TCPServer
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, int(port)))
            s.listen(1)  # with SO_REUSEADDR, two binds to the same port collide only once one listens
        except (OSError, ValueError, TypeError) as e:  # as the start
            why = f"cannot listen there ({e})"
    say(not why, f"listen on {gw.listen}" + (f": {why}" if why else ""))
    say(True, f"jobs and user tools are told to reach the gateway at {gw.url}")
    why = place(cfg["key_socket"])
    say(not why, f"keys handed out at {cfg['key_socket']}" + (f": {why}" if why else ""))
    for exe in ("sbatch", "squeue", "scancel", "scontrol", "sacctmgr", "sshare"):
        say(bool(shutil.which(exe)), f"Slurm command `{exe}`" + ("" if shutil.which(exe) else " not found"))
    for name, m in gw.models.items():
        say(os.path.isfile(m.sbatch), f"model {name}: job script {m.sbatch}" + ("" if os.path.isfile(m.sbatch) else " not found"))
        if os.path.isfile(m.sbatch):
            why = changeable(m.sbatch, {0})
            say(not why, f"model {name}: only root can change its job script (llm-up runs it as the user)" + (f": {why}" if why else ""))
        try:
            srv = server_says(script_pairs(m.sbatch))
        except OSError:
            srv = None
        if srv is not None:  # (the worker reads the command it starts, variables expanded: that is what counts)
            later = {"seqs": "--max-num-seqs", "active": "--max-num-active-seqs", "dp": "-dp", "policy": "--scheduling-policy"}
            if srv["variables"]:
                note(f"model {name}: its job script gives {', '.join(later[v] for v in srv['variables'])} as a shell variable:"
                     " the worker in each job reads the value it is started with, and the job is not shared without a number"
                     " and --scheduling-policy priority")
            if "seqs" not in srv["variables"]:
                say(srv["places"] is not None, f"model {name}: job name {m.job_name}; its job script says how many requests its"
                    " server runs at once (vLLM: --max-num-seqs)" + (f": {srv['places']} a job" if srv["places"] else
                    ": it does not, and the gateway would not know when a job is full (more would wait inside the server, paying,"
                    " in the order they came); a job of it is not shared"))
            if "policy" not in srv["variables"]:
                say(srv["policy"] == "priority", f"model {name}: its server starts what waits in the gateway's order (vLLM:"
                    " --scheduling-policy priority)" + ("" if srv["policy"] == "priority" else f": it says {srv['policy']}, so the"
                    " parts of a request that waits in the server would start in the order they came; a job of it is not shared"))
            if srv["queued"]:
                said = ", ".join({"queued": "--max-num-queued-reqs", "queued_tokens": "--max-num-queued-tokens"}[q] for q in srv["queued"])
                note(f"model {name}: its server turns away requests beyond its {said}, whatever their place in the gateway's"
                     " order (counted over all its data-parallel ranks)")
    lowest = {}  # partition -> the users' lowest QoS there (what a shared request is numbered by)
    try:
        gw.update_facts(full=True)
        lowest = {m.partition or "": factsmod.lowest_qos(gw.facts, m.partition) for m in gw.models.values()}
    except Exception as e:  # noqa: BLE001  (said, and the rest is checked all the same)
        note(f"cannot read who may use the models now ({e}): the order of the users' lowest QoS is not checked")
    for part, qs in sorted(lowest.items()):
        h = factsmod.heights(gw.preempts, qs)
        apart = [f"{a} and {b}" for a, b in itertools.combinations(sorted(qs), 2)
                 if h[a] != h[b] and b not in gw.preempts.get(a, ()) and a not in gw.preempts.get(b, ())]
        if apart:
            note(f"partition {part or '(the default)'}: of the users' lowest QoS, {'; '.join(apart)} cannot preempt each"
                 " other, so Slurm orders their jobs by priority, while a shared server's order puts them by how far each is"
                 " up the chain of \"can preempt\" among those QoS: parts of requests that wait in the server may start in"
                 " another order than Slurm's (the gateway's own queue keeps Slurm's)")
    say(os.access(".", os.W_OK), f"keys, the request log and usage are kept in {os.getcwd()}")
    check_slurm(gw.models, say, note, poll_s=gw.poll_s, facts=gw.facts_path, lowest=lowest, place=gw.place_name,
                do=lambda text: print("do    " + text), time_min=gw.time_min)
    print("config looks usable" if not bad else f"{bad} problem(s)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(prog="yawn-gateway", description="An OpenAI-compatible gateway for model servers that run as Slurm jobs.")
    ap.add_argument("config", help="the gateway's JSON config (see examples/config.json)")
    ap.add_argument("--check", action="store_true", help="read the config, say what would be done and what is missing, and exit")
    ap.add_argument("--version", action="version", version=VERSION)
    args = ap.parse_args()
    try:
        with open(args.config) as f:
            cfg = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit(f"cannot read the config {args.config}: {e}")
    if not isinstance(cfg, dict):
        sys.exit(f"the config {args.config} must be a JSON object")
    os.umask(0o077)  # keys, the request log and usage are for this account only (jobs inherit this, too)
    gw = Gateway(cfg)
    if args.check:
        sys.exit(check(cfg, gw))
    handler = make_handler(gw)
    addr = gw.listen
    try:  # everything is bound before the gateway says it listens: a problem stops the start, with the address
        host, port = addr.rsplit(":", 1)
        srv = TCPServer((host, int(port)), handler)
        srv.slots = gw.conn_slots
        gw.clear_leftovers()  # (once its port is this gateway's: a second one started by mistake stops before, touching nothing)
        addr = "key_socket " + cfg["key_socket"]
        key_srv = gw.key_socket(os.path.expanduser(cfg["key_socket"]))
    except (OSError, ValueError, TypeError) as e:  # TypeError/ValueError: a name or path that cannot be encoded
        sys.exit(f"cannot listen on {addr}: {e}")
    # Python 3.8 (and 3.9 before bpo-44434 was fixed) has glibc load libgcc_s when a thread first ends, and the
    # process aborts if that fails for want of a file descriptor. Let one thread end now, while descriptors are free.
    warm = threading.Thread(target=lambda: None)
    warm.start()
    warm.join()
    gw.update_facts(full=True)  # (where the shared jobs go, and what is known of the users, before the first request)
    gw.check_standby()
    threading.Thread(target=gw.key_server, args=(key_srv,), daemon=True).start()
    threading.Thread(target=gw.poller, daemon=True).start()
    signal_stop = threading.Event()

    def bye(*_):
        signal_stop.set()

    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    log(f"YAWN gateway {VERSION} listening on {gw.listen}; models: {', '.join(gw.models)}")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    signal_stop.wait()
    try:
        gw.meter.save()  # the model's jobs go on; the next start finds them again by name
    except OSError:
        pass
    log("stopped")


if __name__ == "__main__":
    main()
