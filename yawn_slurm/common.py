# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""Shared bits of the user tools (llm-key, llm-up). Everything they need comes from the gateway itself,
over the key socket: the caller's key, the gateway's address, and the job scripts. There is no site file."""
import json
import os
import pwd
import re
import socket
import subprocess
import sys

if sys.version_info < (3, 8):
    sys.exit("these tools need Python 3.8 or later (this is %d.%d)" % sys.version_info[:2])

SOCKET = os.path.expanduser(os.environ.get("YAWN_SOCKET", "/run/yawn/key.sock"))


def ask(cmd):
    """One line from the gateway's key socket. The kernel tells the gateway who is asking."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(SOCKET)
        s.sendall(cmd.encode() + b"\n")
        line = s.makefile().readline().strip()
    except OSError as e:
        sys.exit(f"the gateway is not answering at {SOCKET}: {e}\n(run this on the host where the gateway runs, or set YAWN_SOCKET)")
    finally:
        s.close()
    if not line or line.startswith("ERROR"):
        sys.exit(line[6:] or "the gateway gave no answer")
    return line


def info():
    """{"key", "url", "models": {NAME: {"sbatch"}}, "job_mark", "job_token", "beat_s"} for the calling user: the mark and
    token are new at every ask, for one job."""
    return json.loads(ask("info"))


def changeable(path, owners):
    """None if `path` (its links followed) and every directory above it belong to one of the uids `owners` and nobody
    else may write to them (root's group counts as root; a directory others may write to, everyone or a group, counts
    only with the sticky bit: nobody but its owner and root may then replace what is in it); else why not."""
    p = os.path.realpath(path)
    while True:
        try:
            st = os.stat(p)
        except OSError as e:
            return f"{p}: {e.strerror}"
        sticky = os.path.isdir(p) and st.st_mode & 0o1000
        if st.st_uid not in owners or (st.st_mode & 0o002 or st.st_mode & 0o020 and st.st_gid != 0) and not sticky:
            return f"{p} may be changed by others (owner uid {st.st_uid}, gid {st.st_gid}, mode {oct(st.st_mode & 0o7777)})"
        if p == os.path.dirname(p):
            return None
        p = os.path.dirname(p)


def slug(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model)


def model_entry(i, model):
    if model not in i["models"]:
        sys.exit(f"unknown model {model!r}. Available: {', '.join(i['models']) or '(none)'}")
    return i["models"][model]


def my_jobs(name):
    out = subprocess.run(["squeue", "-a", "-h", "-u", pwd.getpwuid(os.getuid()).pw_name, "-n", name, "-o", "%i|%T"],
                         capture_output=True, text=True).stdout
    return [line.split("|") for line in out.splitlines() if line.strip()]


def submit(name, script, env, qos, time_limit, mark=None):
    c = ["sbatch", "--parsable", "--export=ALL", "-J", name] + (["--comment", mark] if mark else [])
    if qos:
        c.append(f"--qos={qos}")
    c.append(f"--time={time_limit}")
    env = {**os.environ, **env}
    env.pop("OPENAI_API_KEY", None)  # (the job needs no key; Slurm keeps a job's environment, and may record it)
    env.pop("SBATCH_ARRAY_INX", None)  # (it would make the job an array, whose tasks share one token and none registers)
    r = subprocess.run(c + [script], capture_output=True, text=True, env=env)
    jid = r.stdout.strip().split(";")[0]
    if r.returncode != 0 or not jid:
        sys.exit(f"sbatch failed: {r.stderr.strip() or r.stdout.strip()}")
    return jid


SERVER_OPTS = {"--max-num-seqs": "seqs", "--max-num-active-seqs": "active", "-dp": "dp", "--data-parallel-size": "dp",
               "--scheduling-policy": "policy", "--max-num-queued-reqs": "queued", "--max-num-queued-tokens": "queued_tokens"}


def server_says(pairs):
    """What a model server's options say (vLLM's: the last of each counts, as its argument parser takes them), from
    (option, value) pairs in their order -> {"places": how many sequences it runs at once (--max-num-seqs, or the smaller
    --max-num-active-seqs, times its data-parallel size), or None if it does not say --max-num-seqs; "policy": its
    --scheduling-policy ("fcfs" if not said); "queued": the --max-num-queued-* it says; "variables": which of the number's
    options and the policy are given as a shell variable ($N), known only when the job runs}. Used by the worker, on the
    command it starts (variables expanded), and by --check, on the job script's text."""
    seen = {}
    for opt, val in pairs:
        name = opt if not opt.startswith("--") else "--" + opt[2:].replace("_", "-")
        if name in SERVER_OPTS:
            seen[SERVER_OPTS[name]] = val.strip("'\"")
    def number(key):
        try:
            n = int(seen[key])
        except (KeyError, ValueError):
            return None
        return n if n > 0 else None
    seqs, active, dp = number("seqs"), number("active"), number("dp") or 1
    places = None if seqs is None else min(seqs, active or seqs) * dp
    return {"places": places, "policy": seen.get("policy", "fcfs"),
            "queued": {k: seen[k] for k in ("queued", "queued_tokens") if k in seen},
            "variables": [k for k in ("seqs", "active", "dp", "policy") if "$" in seen.get(k, "")]}


def option_pairs(args):
    """(option, value) pairs of a command's arguments: --opt=value, and --opt value (each option with the word after it;
    a flag without a value pairs with the next option, which is then paired again with its own value)."""
    out = []
    for i, a in enumerate(args):
        if a.startswith("-") and "=" in a:
            out.append(tuple(a.split("=", 1)))
        elif a.startswith("-") and i + 1 < len(args):
            out.append((a, args[i + 1]))
    return out


def script_pairs(path):
    """(option, value) pairs in a job script's text, outside comment lines, in order (what --check can see: variables
    are not expanded)."""
    with open(path) as f:
        text = "\n".join(ln for ln in f.read().splitlines() if not ln.lstrip().startswith("#"))
    return re.findall(r"(?<![\w-])(--?[A-Za-z][\w-]*)(?:=|[ \t]+)(\S+)", text)
