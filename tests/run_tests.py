# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for the gateway with a stand-in Slurm and model server (no GPU, no Slurm needed).

python3 tests/run_tests.py [WORKDIR]

Every model job runs the shipped examples/model.sbatch, so the template and yawn_slurm.worker are tested as they are.
The stand-ins behave like the real ones where it matters: the model server guards only /v1 with its key (like
vLLM), and the stand-in Slurm stops jobs with SIGTERM first (like Slurm).
"""
import errno
import functools
import itertools
import json
import os
import pwd
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
W = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="yawn-")
os.makedirs(W, exist_ok=True)
BASE = int(os.environ.get("GW_TEST_BASE", "18180"))  # change it to run two test runs side by side
GWPORT, EDGEPORT = BASE, BASE + 5
FS = [sys.executable, os.path.join(HERE, "fakeslurm.py")]
SOCK = os.path.join(W, "key.sock")
RUN_FACTS = os.path.join(W, "fakesettle", "facts.json")  # what the stand-in settling role writes for the gateways the tests run
SETTLE = []  # (its process)
ENV = {**os.environ, "FAKESLURM_DIR": os.path.join(W, "slurm"), "FAKESLURM_PEND": "0", "FAKESLURM_REQUEUE_DELAY": "2",
       "PATH": os.path.join(W, "bin") + os.pathsep + os.environ["PATH"],
       "PYTHONPATH": ROOT + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
       "YAWN_SOCKET": SOCK, "USER": "not-me", "LOGNAME": "not-me",  # names are taken from the uid, never from these
       "YAWN_IDLE_S": "1", "YAWN_HANDBACK_S": "1",  # old knobs: a worker that still read them would stop own jobs
       "FAKE_VLLM_LOG": os.path.join(W, "vllm_events.log")}  # what the stand-in servers do with each sequence
SLURM_CMDS = ("sbatch", "squeue", "scancel", "scontrol", "sacctmgr", "sshare", "sprio", "sacct")  # stand-ins on PATH (W/bin)
MOD = {"llm-up": "yawn_slurm.up", "llm-key": "yawn_slurm.key"}
SB = os.path.join(ROOT, "examples", "model.sbatch")  # the shipped template; a copy (W/model.sbatch, 0644) and variants, made in setup():
EQ, GPU2, NODRAIN, NOPART, GPUX, SLOW, SEQ8, SEQMIX, SEQOUT, SEQ1, SEQ2, NOSEQ, FCFS, SEQDP, QUEUED, KV2 = (os.path.join(W, f) for f in (
    "eq.sbatch", "gpu2.sbatch", "nodrain.sbatch", "nopart.sbatch", "gpux.sbatch", "slow.sbatch", "seq8.sbatch", "seqmix.sbatch",
    "seqout.sbatch", "seq1.sbatch", "seq2.sbatch", "noseq.sbatch", "fcfs.sbatch", "seqdp.sbatch", "queued.sbatch", "kv2.sbatch"))
# --shutdown-timeout=20; the partition gpu2; no --shutdown-timeout; a partition that does not exist; the partition gpux; a
# slow start; 8 sequences at a time in the server (--max_num_seqs=8); a comment with a lower number, then 32 overridden by
# 6; 5 set on a line of its own and passed on, then 40 after it on the exec line; 1 and 2 at a time; no --max-num-seqs;
# the server's own order (fcfs); 4 at a time on each of 2 data-parallel ranks, 3 of them active; a queue limit; a server
# whose memory holds 2 sequences though it says 4
ME = pwd.getpwuid(os.getuid()).pw_name
results = []


def check(name, ok, detail=""):
    ok = bool(ok)
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (f"   [{detail}]" if detail and not ok else ""), flush=True)


def fs(*a):
    return subprocess.run(FS + list(a), env=ENV, capture_output=True, text=True).stdout.strip()


def tool(name, *a):
    r = subprocess.run([sys.executable, "-m", MOD[name]] + list(a), env=ENV, capture_output=True, text=True)
    return r.stdout + r.stderr


def job_of(model, prefix="yawn-"):
    out = fs("squeue", "-h", "-n", prefix + model, "-o", "%i|%T|%r|%N|%S")
    return out.split("|") if out else None


def req(model, key="k-alice", stream=False, extra=None, path="/v1/chat/completions", port=None, timeout=120):
    body = {"model": model, **({} if path.endswith("/embeddings") else  # (an embedding request has no messages unless it says)
                               {"messages": [{"role": "user", "content": "hello"}], "stream": stream}), **(extra or {})}
    r = urllib.request.Request(f"http://127.0.0.1:{port or GWPORT}{path}", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()
    except Exception as e:  # noqa: BLE001  a dropped connection is a failure the tests must see, not crash on
        return 0, {}, f"{type(e).__name__}: {e}"


def wait_ok(model, limit=30, **kw):
    t0 = time.time()
    while True:
        code, h, b = req(model, **kw)
        if code == 200 or time.time() - t0 > limit:
            return code, h, b
        time.sleep(1)


def raw(port_or_path, data, close_after=None):
    """Send raw bytes over TCP (port) or a Unix socket (path); return what comes back (b"" if the connection is closed first)."""
    s = socket.socket(socket.AF_UNIX if isinstance(port_or_path, str) else socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(30)
    s.connect(port_or_path if isinstance(port_or_path, str) else ("127.0.0.1", port_or_path))
    s.sendall(data)
    if close_after is not None:
        time.sleep(close_after)
        s.close()
        return b""
    out = b""
    while True:
        try:
            b = s.recv(65536)
        except OSError:
            break
        if not b:
            break
        out += b
    s.close()
    return out


def post_raw(path, body, key="k-alice"):
    b = body if isinstance(body, bytes) else json.dumps(body).encode()
    return (f"POST {path} HTTP/1.0\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(b)}\r\n\r\n").encode() + b


def worker_of(pid, job):
    """Whether process `pid` is the worker of this run's fake Slurm job `job` (its environment names the job, and this
    run's gateway: runs side by side number their jobs alike)."""
    try:
        env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
        cmd = open(f"/proc/{pid}/cmdline", "rb").read()
    except OSError:
        return False
    return bool(job) and f"SLURM_JOB_ID={job}".encode() in env and f"YAWN_GATEWAY=http://127.0.0.1:{GWPORT}".encode() in env \
        and b"yawn_slurm.worker" in cmd


def uds_of(job):
    """The Unix socket the model server of this run's fake Slurm job `job` listens on (from its command line), or None."""
    for d in [d for d in os.listdir("/proc") if d.isdigit()]:
        try:
            env = open(f"/proc/{d}/environ", "rb").read().split(b"\0")
            cmd = open(f"/proc/{d}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if f"SLURM_JOB_ID={job}".encode() in env and f"YAWN_GATEWAY=http://127.0.0.1:{GWPORT}".encode() in env \
                and b"--uds" in cmd and any(c.endswith(b"fake_vllm.py") for c in cmd):
            return cmd[cmd.index(b"--uds") + 1].decode()
    return None


def ledger(name="ledger.jsonl"):
    try:
        return [json.loads(line) for line in open(os.path.join(W, name))]
    except OSError:
        return []


def gwlog():
    return open(os.path.join(W, "gw.log")).read()


def worker_port(pattern):
    """The port of a job's worker, from the gateway's log (the last match)."""
    m = re.findall(pattern + r" at 127\.0\.0\.1:(\d+)", gwlog())
    return int(m[-1]) if m else None


def mode(name):
    return oct(os.stat(os.path.join(W, name)).st_mode & 0o777) if os.path.exists(os.path.join(W, name)) else "missing"


def seated(x, n):
    """A job (in-process) whose server runs `n` sequences at once, as its worker says when it registers."""
    x.seats = x.primary.seats_known = n
    return x


# model name -> how its stand-in server behaves: [startup s, chunks, chunk s], "crash" or "stuck"
PARAMS = {"m1": [3, 5, 0.05], "q": [1, 10, 0.1], "m2": [1, 60, 0.1], "o": [1, 5, 0.05],
          "bad": "crash", "stuck": "stuck", "slow": [1, 40, 0.1], "sb": [1, 5, 0.05], "pc": [1, 5, 0.05], "dr": [1, 80, 0.1], "bl": [1, 5, 0.1], "cx": [4, 5, 0.05], "hc": [8, 5, 0.05], "s1": [1, 10, 0.1],
          "dq": [1, 80, 0.1], "dy": [1, 5, 0.05, 4], "ya": [1, 5, 0.05], "yb": [1, 5, 0.05], "yc": [1, 5, 0.05], "yd": [1, 5, 0.05],
          "ye": [6, 5, 0.05], "sx": [1, 80, 0.1], "gs": [1, 5, 0.05], "uu": [1, 5, 0.05], "kk": [1, 20, 0.1, 0, 0, 2], "kv": [1, 20, 0.1],
          "cg": [1, 80, 0.1], "cc": [1, 10, 0.1], "ld": [30, 5, 0.05]}
MODELS = {"m1": {}, "q": {"sbatch": SEQ2}, "m2": {}, "o": {},
          "bad": {"retry_after_failure_s": 60}, "stuck": {"start_timeout_s": 3}, "sb": {}, "pc": {}, "dr": {}, "bl": {}, "cx": {}, "hc": {}, "s1": {"sbatch": SEQ1},
          "dq": {"sbatch": EQ}, "dy": {}, "ya": {}, "yb": {}, "yc": {"sbatch": GPU2}, "yd": {"sbatch": GPUX}, "ye": {}, "gs": {}, "sx": {"sbatch": SEQ1},
          "ps": {"sbatch": SLOW}, "lx": {"sbatch": GPU2}}
# Slurm settings that give the shared job its place (read by --check): its own QoS `yawn`, preemptible by every
# other QoS at once, used only by the gateway's account, counting for nobody.
GOOD = {"scontrol_config": "ClusterName = c1\nAccountingStorageEnforce = associations,limits,qos,safe\n"
                           "PreemptType = preempt/qos\nPreemptMode = REQUEUE\nPreemptExemptTime = 00:00:00\nKillWait = 30 sec\n"
                           "GresTypes = gpu\nAccountingStorageTRES = cpu,mem,billing,gres/gpu\nPrivateData = none\n"
                           "PriorityType = priority/multifactor\nPriorityFlags = \nPriorityWeightFairShare = 10000\nPriorityUsageResetPeriod = NONE\n"
                           "PriorityWeightQOS = 1000\nPriorityWeightAssoc = 0\nPriorityWeightAge = 0\nPriorityMaxAge = 7-00:00:00\n"
                           "JobSubmitPlugins = (null)\nPrioritySiteFactorPlugin = (null)\nPriorityDecayHalfLife = 28-00:00:00\n",
        "sacctmgr_qos": "normal|00:00:00|yawn,low,cheap|cluster|1.000000||20\nlow|00:00:00|yawn,cheap|cluster|1.000000||10\n"
                        "cheap|00:00:00|yawn|cluster|0.500000||10\nother|00:00:00|yawn|cluster|1.000000||20\nyawn|00:00:00||cluster|0.000000||0" + "|" * 14 + "NoReserve\n"
                        "a1|00:00:00|yawn,b1|cluster|1.000000||5\nb1|00:00:00|yawn|cluster|0.700000||15\n"
                        "free|00:00:00|yawn,lowz|cluster|1.000000||20|||||||10\nlowz|00:00:00|yawn|cluster|0.300000||10|||||||0\n"
                        "nogpu|00:00:00|yawn|cluster|1.000000||10|gres/gpu=0\nwhole|00:00:00|yawn|cluster|1.000000||20\n"
                        "half|00:00:00|yawn|cluster|0.500000||20\npu0|00:00:00|yawn|cluster|1.000000||10" + "|" * 12 + "gres/gpu=0\n",
        "sacctmgr_assoc": "root||normal|\nservice||yawn||gres/gpu=4" + "|" * 13 + f"0\nservice|{ME}|yawn|\nhpc||normal,low|\nhpc|alice|normal,low|\n"
                          "hpc|bob|normal,low|\nhpc|erin|cheap|\nlabx|dave|normal|\nhpc|ivy|normal,cheap|\nhpc|fred|other|\nhpc|gina|normal||gres/gpu=0||\n"
                          "hpc|kate|normal||||||||||||50\nhpc|lena|low|\nhpc|hank|normal|||0|\nhpc|iris|normal||||0\nhpc|pat|normal|cpu|\nhpc|mona|normal|\nlabx|mona|normal|\n"
                          # rows of another cluster: not this one's (a limit on `service` holds only the gateway: allowed)
                          + "|".join(["service", ME, "normal"] + [""] * 10 + ["c2"]) + "\n" + "|".join(["hpc", "olga", "normal"] + [""] * 10 + ["c2"]) + "\n"
                          # another cluster lists pete and uma first: here pete is in normal and uma's default is hpc
                          + "|".join(["hpc", "pete", "low"] + [""] * 10 + ["c2"]) + "\nhpc|pete|normal|\n"
                          + "|".join(["labx", "uma", "normal"] + [""] * 10 + ["c2"]) + "\nhpc|uma|normal|\n"
                          "hpc|ravi|a1,b1||||||||||||100\nhpc|gus|normal||||||0\nhpc|hal|normal|||||||0\n"
                          "hpc|nina|normal|\nhpc|pia|normal|\nhpc|quin|normal|\nhpc|olaf|normal|\n"
                          "hpc|vic|low|\nhpc2|vic|normal|||||||||||||Yes\n"  # vic's default is hpc2, not the first row
                          "hpc|bea|free|||0|\nhpc|cal|free,lowz|\n"  # the QoS's limits decide over the association's
                          "hpc|dan|nogpu|\nhpc3||normal||||||0\nhpc3|fay|normal|\n"  # a QoS without GPUs; an account above with GrpJobs 0
                          "hpc|hugo|whole,half|\nhpc|puma|pu0|\n"  # two QoS alike but for their UsageFactor; one with no GPUs a user
                          "labA||normal|||||hpc\nlabA|wes|normal|\nlabxsub||normal|||||labx\nlabxsub|xena|normal|\n"  # accounts below others
                          "labB||normal|||||labA\nlabB|ulla|normal|\n"  # and one below that
                          + "|".join(["labx", "zed", "normal"] + [""] * 10 + ["c2", "1000"]) + "\n",  # another cluster's priority
        "partition.gpu": "PartitionName=gpu AllowGroups=ALL AllowAccounts=hpc,hpc2,hpc3,service AllowQos=normal,low,cheap,yawn,a1,b1,free,lowz,nogpu,whole,half,pu0 QoS=N/A Nodes=n1"
                         " TRESBillingWeights=CPU=0,GRES/gpu=1\n",
        "partition.gpu2": "PartitionName=gpu2 AllowGroups=ALL DenyAccounts=labx DenyQos=cheap QoS=N/A Nodes=n2\n",
        "partition.gpux": "PartitionName=gpux AllowGroups=ALL QoS=N/A Nodes=n1\n",  # another name for gpu's node
}


def slurm_settings(**change):
    os.makedirs(os.path.join(W, "slurm"), exist_ok=True)
    for f, text in {**GOOD, **change}.items():
        open(os.path.join(W, "slurm", f), "w").write(text)


def place(sub):  # a working directory for another gateway, with the same keys
    d = os.path.join(W, sub)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(W, "keys.json")):
        open(os.path.join(d, "keys.json"), "w").write(open(os.path.join(W, "keys.json")).read())
    return d


def start_gateway(name="config.json", log="gw.log", cwd=None):
    return subprocess.Popen([sys.executable, "-m", "yawn_slurm.gateway", os.path.join(W, name)], env=ENV, cwd=cwd or W,
                            stderr=open(os.path.join(W, log), "a"))


def setup():
    os.makedirs(os.path.join(W, "bin"), exist_ok=True)
    json.dump(PARAMS, open(os.path.join(W, "params.json"), "w"))
    stub = os.path.join(W, "bin", "vllm")  # stands in for the `vllm` command the shipped job scripts call
    open(stub, "w").write(f"""#!{sys.executable}
import json, os, sys, time
a = sys.argv[1:]
if a[0] == "serve":
    p = json.load(open({os.path.join(W, "params.json")!r})).get(a[1], [1, 5, 0.05])
    if p == "crash":
        time.sleep(1); sys.exit(1)
    if p == "stuck":
        time.sleep(3600)
    opts = [x for i, x in enumerate(a[2:]) if x != "--uds" and (i == 0 or a[2:][i - 1] != "--uds")]  # (--shutdown-timeout,
    os.execv(sys.executable, [sys.executable, {os.path.join(HERE, "fake_vllm.py")!r}, "--uds", a[a.index("--uds") + 1]]  # --max-num-seqs ...:
             + [str(x) for x in p] + opts)  # the stand-in reads them as vLLM does)
""")
    os.chmod(stub, 0o755)
    for c in SLURM_CMDS:  # the stand-in Slurm, found on PATH like the real one
        f = os.path.join(W, "bin", c)
        open(f, "w").write(f"#!/bin/sh\nexec {sys.executable} {os.path.join(HERE, 'fakeslurm.py')} {c} \"$@\"\n")
        os.chmod(f, 0o755)
    open(os.path.join(W, "bin", "sleep.sh"), "w").write("#!/bin/bash\nexec sleep 3600\n")
    if not os.path.exists(os.path.join(W, "bin", "python3")):
        os.symlink(sys.executable, os.path.join(W, "bin", "python3"))  # the job script says `python3 -m yawn_slurm.worker`
    sb = os.path.join(W, "model.sbatch")  # (the configs' job script: the tests change its mode, not the tree's)
    tpl = open(SB).read()
    open(sb, "w").write(tpl)
    os.chmod(sb, 0o644)
    assert "--shutdown-timeout 20" in tpl and "#SBATCH --partition=gpu " in tpl
    open(EQ, "w").write(tpl.replace("--shutdown-timeout 20", "--shutdown-timeout=20"))
    open(GPU2, "w").write(tpl.replace("#SBATCH --partition=gpu ", "#SBATCH --partition=gpu2 "))
    open(NODRAIN, "w").write(tpl.replace(" --shutdown-timeout 20", ""))
    open(NOPART, "w").write(tpl.replace("#SBATCH --partition=gpu ", "#SBATCH --partition=nope "))
    open(GPUX, "w").write(tpl.replace("#SBATCH --partition=gpu ", "#SBATCH --partition=gpux "))
    assert tpl.count("exec python3 -m yawn_slurm.worker") == 1  # the site's set-up before the worker runs (a module, a container)
    open(SLOW, "w").write(tpl.replace("exec python3 -m yawn_slurm.worker", "sleep 4\nexec python3 -m yawn_slurm.worker"))
    assert tpl.count(" --max-num-seqs 64 --scheduling-policy priority\n") == 1  # (the example's number and order)
    seqs = " --max-num-seqs 64"
    open(SEQ8, "w").write(tpl.replace(seqs, " --max_num_seqs=8"))  # (vLLM takes both)
    open(SEQMIX, "w").write(tpl.replace("exec python3 -m yawn_slurm.worker", "# (tried with --max-num-seqs 1 once)\nexec python3 -m"
                                        " yawn_slurm.worker").replace(seqs, " --max-num-seqs 32 --max-num-seqs  6"))  # (vLLM takes the last)
    open(SEQOUT, "w").write(tpl.replace("exec python3 -m yawn_slurm.worker", 'SEQS="--max-num-seqs 5"\nexec python3 -m yawn_slurm.worker')
                            .replace(seqs, " $SEQS --max-num-seqs 40"))
    open(SEQ1, "w").write(tpl.replace(seqs, " --max-num-seqs 1"))
    open(SEQ2, "w").write(tpl.replace(seqs, " --max-num-seqs 2"))
    open(NOSEQ, "w").write(tpl.replace(seqs, ""))
    open(FCFS, "w").write(tpl.replace(" --scheduling-policy priority", ""))
    open(SEQDP, "w").write(tpl.replace(seqs, " --max-num-seqs 4 --max-num-active-seqs 3 -dp 2"))
    open(QUEUED, "w").write(tpl.replace(seqs, seqs + " --max-num-queued-reqs 10"))
    open(KV2, "w").write(tpl.replace(seqs, " --max-num-seqs 4 --fake-kv 2"))
    for f in (EQ, GPU2, NODRAIN, NOPART, GPUX, SLOW, SEQ8, SEQMIX, SEQOUT, SEQ1, SEQ2, NOSEQ, FCFS, SEQDP, QUEUED, KV2):
        os.chmod(f, 0o644)  # (as the configs' job script: llm-up runs none that others may change, whatever the umask)
    json.dump({"k-alice": "alice", "k-bob": "bob", "k-carol": "carol", "k-dave": "dave", "k-erin": "erin", "k-ivy": "ivy",
               "k-fred": "fred", "k-gina": "gina"},
              open(os.path.join(W, "keys.json"), "w"))
    os.makedirs(os.path.join(W, "slurm"), exist_ok=True)
    json.dump({"yawn-bl": 2}, open(os.path.join(W, "slurm", "billing.json"), "w"))  # Slurm bills the job `bl` at 2 a second
    open(os.path.join(W, "slurm", "refuse"), "w").write("yawn-q+ yawn-s1+ yawn-cc+")  # the order tests need fixed slots: no extra jobs
    cfg = {"listen": f"127.0.0.1:{GWPORT}", "key_socket": SOCK,
           "hold_s": 3, "hold_loading_s": 30, "poll_s": 1, "beat_ttl_s": 5, "max_waiting_per_user": 8,
           "models": {n: {"sbatch": sb, **c} for n, c in MODELS.items()}}
    json.dump(cfg, open(os.path.join(W, "self.json"), "w"), indent=1)  # (no settling role: the gateway reads the facts itself)
    json.dump({**cfg, "facts": RUN_FACTS}, open(os.path.join(W, "config.json"), "w"), indent=1)  # (the stand-in's: fake_settle.py)
    edge = {"listen": f"127.0.0.1:{EDGEPORT}", "key_socket": os.path.join(W, "edge-key.sock"), "max_connections": 2, "client_timeout_s": 2,
            "max_body_mb": 1, "backend_timeout_s": 1, "poll_s": 1, "hold_loading_s": 30,
            "models": {"slow": {"sbatch": sb}}, "facts": RUN_FACTS}
    json.dump(edge, open(os.path.join(W, "edge.json"), "w"))


def start_settle():
    """The stand-in settling role at its write stage (tests/fake_settle.py), for the gateways the tests run."""
    os.makedirs(os.path.dirname(RUN_FACTS), exist_ok=True)
    SETTLE.append(subprocess.Popen([sys.executable, os.path.join(HERE, "fake_settle.py"), RUN_FACTS, ME, "0.5"], env=ENV,
                                   stdout=subprocess.DEVNULL, stderr=open(os.path.join(W, "settle.log"), "a")))
    t0 = time.time()
    while not os.path.exists(RUN_FACTS) and time.time() - t0 < 30:
        time.sleep(0.2)


def fresh_facts():
    """Wait until the stand-in settling role has written the facts twice from now: the second read Slurm as it is now."""
    for _ in range(2):
        t0 = time.time()
        while time.time() - t0 < 30:
            try:
                if os.stat(RUN_FACTS).st_mtime > t0:
                    break
            except OSError:
                pass
            time.sleep(0.1)


def stop_settle():
    for p in SETTLE:
        p.kill()
        p.wait()
    SETTLE.clear()


def main():
    print(f"workdir {W}")
    setup()
    slurm_settings()
    start_settle()
    try:
        return tests()
    finally:
        stop_settle()


def tests():
    FACTS = os.path.join(W, "facts.json")  # what a settling role writes (contrib/slurm-settle)
    json.dump({"t": time.time(), "preempts": {}, "users": {}, "fsterm": {}, "own": {},
               "settled": {"t": time.time(), "why": None, "usage_t": time.time(), "site_own": 0, "stage": "write"}}, open(FACTS, "w"))
    json.dump({**json.load(open(os.path.join(W, "config.json"))), "facts": FACTS}, open(os.path.join(W, "check.json"), "w"))
    r = subprocess.run([sys.executable, "-m", "yawn_slurm.gateway", "--check", os.path.join(W, "check.json")], env=ENV, cwd=W,
                       capture_output=True, text=True)
    sys.path.insert(0, ROOT)
    from yawn_slurm.common import changeable  # (the job scripts live in this run's directory: root's only when run as root)
    others = changeable(os.path.join(W, "model.sbatch"), {0})

    def case(name, mode, gid=None, fmode=0o644):  # W/cases/NAME/s: a job script in a directory of this mode
        d = os.path.join(W, "cases", name)
        os.makedirs(d, exist_ok=True)
        os.chmod(os.path.join(W, "cases"), 0o755)
        f = os.path.join(d, "s")
        open(f, "w").write("#!/bin/bash\n")
        os.chmod(f, fmode)
        if gid is not None:
            os.chown(d, -1, gid)
        os.chmod(d, mode)
        return f
    mine = {0, os.getuid()}
    plain = changeable(case("plain", 0o755), mine)
    other_gid = 1 if os.getuid() == 0 else os.getgid()
    refused_ = {"o+w": changeable(case("open", 0o777), mine), "file o+w": changeable(case("filew", 0o755, fmode=0o646), mine),
                "g+w": changeable(case("group", 0o775, other_gid), mine) if other_gid else "(skipped: gid 0)"}
    link = os.path.join(W, "cases", "link")
    if not os.path.lexists(link):
        os.symlink(os.path.join(W, "cases", "open", "s"), link)  # (in a directory of its own owner: to a script in an open one)
    refused_["link to o+w"] = changeable(link, mine)
    sticky = changeable(case("sticky", 0o1777), mine) or (changeable(case("stickyg", 0o1775, other_gid), mine) if other_gid else None)
    check("changeable (llm-up's check): a job script is refused when others may change it or a directory above it (written to by"
          " everyone without the sticky bit, or by a group other than root's), also through a link; one in a sticky directory (one"
          " its group may write to too), or where only its owners write, is not", all(refused_.values()) and plain is None and sticky is None,
          f"plain={plain} sticky={sticky} {refused_}")

    def usable(code, out):  # no error; when not run as root, but for the job scripts others than root may change
        errors = [ln for ln in out.splitlines() if ln.startswith("ERROR")]
        return code == 0 and "config looks usable" in out if not others else \
            bool(errors) and all("only root can change its job script" in ln for ln in errors)
    check("--check: reads the config and reports what it would do (and, where others than root may change a job script, says"
          " so: llm-up runs it as the user)", usable(r.returncode, r.stdout), r.stdout[-400:] + r.stderr[-200:])

    def check_says(cfg="check.json", **change):
        slurm_settings(**change)
        r = subprocess.run([sys.executable, "-m", "yawn_slurm.gateway", "--check", os.path.join(W, cfg)], env=ENV, cwd=W,
                           capture_output=True, text=True)
        slurm_settings()
        return r.returncode, r.stdout + r.stderr

    Q, A, C, PG = GOOD["sacctmgr_qos"], GOOD["sacctmgr_assoc"], GOOD["scontrol_config"], GOOD["partition.gpu"]
    from yawn_slurm.slurmcheck import check_slurm
    STANDBY_MODELS = {"m": types.SimpleNamespace(partition="gpu"), "g2": types.SimpleNamespace(partition="gpu2")}
    HOLD_SAYS = ("cannot preempt yawn", "GraceTime", "PreemptExemptTime of", "it must be ended or requeued", "a partition for the shared",
                 "a QoS for the shared", "partition gpu's QoS", "no group limit of the accounts", "min_exempt_priority", "QoS yawn preempts",
                 "does not allow QoS", "right below root", "Fairshare 0", "holds no user but", "Slurm preempts jobs", "held to as well")
    UNDER = A.replace("service||yawn||gres/gpu=4", "service||yawn||gres/gpu=4|||hpc", 1)  # (the account below hpc)
    standby_seen = []
    for what, change, says in [
            ("a QoS that cannot preempt the shared job's", {"sacctmgr_qos": Q.replace("low|00:00:00|yawn,cheap|", "low|00:00:00|cheap|")},
             "these QoS cannot preempt yawn: low"),
            ("a grace time on the shared job's QoS", {"sacctmgr_qos": Q.replace("yawn|00:00:00|", "yawn|00:00:40|")}, "QoS yawn has GraceTime 40 s"),
            ("Slurm may forget a stopped job before the gateway sees how it ended", {"scontrol_config": C + "MinJobAge = 20 sec\n"},
             "MinJobAge is 20 s"),
            ("preemption by partition priority, where no partition is below the others on the GPUs",
             {"scontrol_config": C.replace("preempt/qos", "preempt/partition_prio")}, "a partition for the shared jobs"),
            ("no preemption at all (preempt/none)", {"scontrol_config": C.replace("preempt/qos", "preempt/none")}, "Slurm preempts jobs"),
            ("preemption by suspending (the GPU is kept)", {"scontrol_config": C.replace("PreemptMode = REQUEUE", "PreemptMode = SUSPEND,GANG")},
             "it must be ended or requeued"),
            ("a priority system other than multifactor", {"scontrol_config": C.replace("priority/multifactor", "priority/basic")}, "Fair Tree"),
            ("a job limit (GrpJobs) on the partition's QoS",
             {"partition.gpu": PG.replace("QoS=N/A", "QoS=gpuq"), "sacctmgr_qos": Q + "gpuq|00:00:00|yawn|cluster|1.000000||0||8\n"},
             "partition gpu's QoS gpuq has GrpJobs=8"),
            ("a job limit (GrpJobs) on an account above the gateway's that others are held to",
             {"sacctmgr_assoc": A.replace("root||normal|\n", "root||normal||||||10\n")}, "no group limit of the accounts"),
            ("a drain time not below KillWait", {"scontrol_config": C.replace("KillWait = 30 sec", "KillWait = 15 sec")}, "below KillWait=15"),
            ("an exemption time on the shared job's QoS", {"sacctmgr_qos": Q.replace("|0.000000|", "|0.000000|00:05:00")}, "PreemptExemptTime of 300 s"),
            ("the shared job's QoS suspended, though the cluster's PreemptMode is REQUEUE",
             {"sacctmgr_qos": Q.replace("yawn|00:00:00||cluster|", "yawn|00:00:00||suspend|")}, "it must be ended or requeued"),
            ("another partition on the same nodes with a QoS that cannot preempt the shared job's",
             {"partition.other": "PartitionName=other AllowQos=stubborn Nodes=n1\n",
              "sacctmgr_qos": Q + "stubborn|00:00:00||cluster|1.000000|\n"}, "(gpu, gpux, other), these QoS cannot preempt yawn: stubborn"),
            ("such a partition hidden from the gateway's account (Hidden, or AllowGroups without it: Slurm shows it only with -a)",
             {"partition.other": "PartitionName=other Hidden=YES AllowQos=stubborn Nodes=n1\n",
              "sacctmgr_qos": Q + "stubborn|00:00:00||cluster|1.000000|\n"}, "(gpu, gpux, other), these QoS cannot preempt yawn: stubborn"),  # (it is read)
            ("other users' jobs hidden from the gateway reading the facts itself", {"cfg": "self.json", "scontrol_config": C.replace("PrivateData = none", "PrivateData = jobs")},
             "PrivateData=jobs"),
            ("preemption exemption by priority at 0 (min_exempt_priority=0: the shared job, of priority 1, is above it)",
             {"scontrol_config": C + "PreemptParameters = min_exempt_priority=0\n"}, "min_exempt_priority"),
            ("usage cleared on a schedule (PriorityUsageResetPeriod)", {"scontrol_config": C.replace("PriorityUsageResetPeriod = NONE", "PriorityUsageResetPeriod = WEEKLY")},
             "PriorityUsageResetPeriod=NONE"),
            ("a fair-share other than Fair Tree", {"scontrol_config": C.replace("PriorityFlags = ", "PriorityFlags = NO_FAIR_TREE")}, "Fair Tree"),
            ("a half-life of 0 (usage reset periods)", {"scontrol_config": C.replace("28-00:00:00", "0")}, "PriorityDecayHalfLife above 0"),
            ("a site_factor plugin (it would overwrite the SiteFactor the settling role writes)",
             {"scontrol_config": C.replace("PrioritySiteFactorPlugin = (null)", "PrioritySiteFactorPlugin = site_factor/table")}, "no site_factor plugin"),
            ("the shared job's QoS may preempt another (a waiting shared job could stop users' jobs)",
             {"sacctmgr_qos": Q.replace("yawn|00:00:00||cluster|", "yawn|00:00:00|low|cluster|")}, "QoS yawn preempts low"),
            ("an association for the model's partition alone (the use would be two jobs)", {"sacctmgr_assoc": A + "hpc|zoe|normal|gpu|\n"},
             "no association is for a model's partition alone"),
            ("an exemption time for the whole cluster", {"scontrol_config": C.replace("PreemptExemptTime = 00:00:00", "PreemptExemptTime = 00:05:00")},
             "PreemptExemptTime of 300 s"),
            ("an exemption time on the partition's QoS (Slurm takes it before the shared job's own)",
             {"partition.gpu": PG.replace("QoS=N/A", "QoS=pxq"), "sacctmgr_qos": Q + "pxq|00:00:00|yawn|cluster|1.000000|00:10:00|0\n"},
             "QoS yawn in partition gpu has a PreemptExemptTime of 600 s"),
            ("a partition that does not allow the shared job's QoS", {"partition.gpu": PG.replace("normal,low,cheap,yawn", "normal,low,cheap")},
             "partition gpu does not allow QoS yawn"),
            ("a partition that denies the shared job's QoS in capitals (DenyQos=YAWN)",
             {"partition.gpu": PG.replace("AllowQos=normal,low,cheap,yawn", "DenyQos=YAWN")}, "partition gpu does not allow QoS yawn"),
            ("a partition that denies the shared job's QoS (scontrol then shows DenyQos)",
             {"partition.gpu": PG.replace("AllowQos=normal,low,cheap,yawn", "DenyQos=yawn")}, "partition gpu does not allow QoS yawn"),
            ("a partition that does not let in the gateway's account", {"partition.gpu": PG.replace("AllowAccounts=hpc,hpc2,hpc3,service", "AllowAccounts=hpc")},
             "jobs of the account service may run there"),
            ("a partition that does not let in the gateway's group", {"partition.gpu": PG.replace("AllowGroups=ALL", "AllowGroups=nosuchgroup")},
             "is in its AllowGroups"),
            ("a partition whose AllowGroups names only a group with blanks in its name that the gateway is not in",
             {"partition.gpu": PG.replace("AllowGroups=ALL", "AllowGroups=no such group")}, "is in its AllowGroups"),
            ("users hidden from the gateway reading the facts itself (PrivateData=users)", {"cfg": "self.json", "scontrol_config": C.replace("PrivateData = none", "PrivateData = users")},
             "PrivateData=users"),
            ("accounts hidden from the gateway reading the facts itself (PrivateData=accounts)", {"cfg": "self.json", "scontrol_config": C.replace("PrivateData = none", "PrivateData = accounts")},
             "PrivateData=accounts"),
            ("a group limit on the partition's QoS (the shared job counts toward it)",
             {"partition.gpu": PG.replace("QoS=N/A", "QoS=gpuq"), "sacctmgr_qos": Q + "gpuq|00:00:00|yawn|cluster|1.000000||0|gres/gpu=8\n"},
             "partition gpu's QoS gpuq has GrpTRES=gres/gpu=8"),
            ("a group limit on an account above the gateway's that others are held to",
             {"sacctmgr_assoc": A.replace("root||normal|", "root||normal||gres/gpu=16|")}, "no group limit of the accounts"),
            ("the gateway reading everyone's facts itself while Slurm hides other users' usage (PrivateData=usage)",
             {"cfg": "self.json", "scontrol_config": C.replace("PrivateData = none", "PrivateData = usage")}, "PrivateData=usage"),
            ("the gateway's account not right below root (its time would move the rank of others)", {"sacctmgr_assoc": UNDER}, "right below root"),
            ("the gateway's account with a Fairshare other than 0", {"sacctmgr_assoc": A.replace("|" * 13 + "0\n", "|" * 13 + "1\n", 1)},
             "with Fairshare 0: it is below root, with Fairshare 1"),
            ("another user in the gateway's account (they would rank below everyone with it)", {"sacctmgr_assoc": A + "service|zack|normal|\n"},
             "holds no user but"),
            ("a QoS with a group limit others in it are held to as well, the only one that could be the place",
             {"sacctmgr_qos": Q.replace("yawn|00:00:00||cluster|0.000000||0|", "yawn|00:00:00||cluster|0.000000||0|gres/gpu=2"),
              "sacctmgr_assoc": A + "hpc|carol|normal,yawn\n"}, "the others who may use it are held to as well"),
            ("no settling role (no \"facts\": use would count in nobody's priority, so the shared models are closed)", {"cfg": "self.json"},
             "the shared models are open")]:
        code, out = check_says(**change)
        if "cfg" not in change:  # the same, read by the gateway while it runs (Gateway.check_standby)
            lost, saved = [], dict(os.environ)
            os.environ.update(ENV)
            try:
                slurm_settings(**change)
                read = check_slurm(STANDBY_MODELS, lambda ok, text: None, lambda text: None, standby=lost)
            finally:
                os.environ.clear()
                os.environ.update(saved)
                slurm_settings()
            standby_seen.append((what, read, bool(lost), any(h in says for h in HOLD_SAYS)))
        if os.path.exists(os.path.join(W, "slurm", "partition.other")):
            os.remove(os.path.join(W, "slurm", "partition.other"))
        check(f"--check: {what} is an error, named", code != 0 and any(ln.startswith("ERROR") and says in ln for ln in out.splitlines()),
              out[-600:])
    wrong = [x for x in standby_seen if x[1] is not True or x[2] != x[3]]
    check("the gateway, reading Slurm's settings again while it runs, counts as broken exactly the checks the shared jobs' place"
          " rests on (each of the cases above alone: a grace time, an exemption, suspending, a group limit, its partitions' QoS,"
          " min_exempt_priority, preemption type, the paying account's place in the tree) and no other",
          standby_seen and not wrong, str(wrong))
    json.dump({**json.load(open(os.path.join(W, "config.json"))), "models": {"nd": {"sbatch": NODRAIN}}}, open(os.path.join(W, "nodrain.json"), "w"))
    r = subprocess.run([sys.executable, "-m", "yawn_slurm.gateway", "--check", os.path.join(W, "nodrain.json")], env=ENV, cwd=W,
                       capture_output=True, text=True)
    check("--check: a job script without --shutdown-timeout is an error (requests running when Slurm stops the job would be cut)",
          r.returncode != 0 and any(ln.startswith("ERROR") and "no --shutdown-timeout" in ln for ln in r.stdout.splitlines()), r.stdout[-600:])
    json.dump({**json.load(open(os.path.join(W, "config.json"))), "models": {"np": {"sbatch": NOPART}}}, open(os.path.join(W, "nopart.json"), "w"))
    r = subprocess.run([sys.executable, "-m", "yawn_slurm.gateway", "--check", os.path.join(W, "nopart.json")], env=ENV, cwd=W,
                       capture_output=True, text=True)
    check("--check: a model whose partition does not exist is an error", r.returncode != 0 and "partition nope: no such partition" in r.stdout,
          r.stdout[-600:])
    var = os.path.join(W, "var.sbatch")  # the number and the order given as shell variables (known when the job runs)
    open(var, "w").write(open(SB).read().replace(" --max-num-seqs 64 --scheduling-policy priority",
                                                 " --max-num-seqs $SEQS --scheduling-policy $ORDER"))
    os.chmod(var, 0o644)
    json.dump({**json.load(open(os.path.join(W, "config.json"))), "models": {
        "s8": {"sbatch": SEQ8}, "ns": {"sbatch": NOSEQ}, "mx": {"sbatch": SEQMIX}, "mo": {"sbatch": SEQOUT}, "ff": {"sbatch": FCFS},
        "dp": {"sbatch": SEQDP}, "qd": {"sbatch": QUEUED}, "vr": {"sbatch": var}}}, open(os.path.join(W, "seats.json"), "w"))
    r = subprocess.run([sys.executable, "-m", "yawn_slurm.gateway", "--check", os.path.join(W, "seats.json")], env=ENV, cwd=W,
                       capture_output=True, text=True)
    lines = r.stdout.splitlines()

    def said(model, kind, text):
        return any(ln.startswith(kind) and f"model {model}:" in ln and text in ln for ln in lines)
    check("--check reads how many sequences a job script's server runs at once (--max_num_seqs=8: 8 a job), and calls a job"
          " script that does not say it an error (the gateway would not know when a job is full), naming only that model",
          said("s8", "ok", "runs at once (vLLM: --max-num-seqs): 8 a job") and said("ns", "ERROR", "it does not")
          and not any(ln.startswith("ERROR") and "it does not" in ln and "model ns:" not in ln for ln in lines), r.stdout[-900:])
    check("of the numbers a job script says outside comments, the last counts (as in vLLM; a comment runs nothing, a number"
          " set on a line of its own and passed on comes before the one after it); --max-num-active-seqs, if lower, and -dp count",
          said("mx", "ok", ": 6 a job") and said("mo", "ok", ": 40 a job") and said("dp", "ok", ": 6 a job"), r.stdout[-900:])
    check("--check calls a server that starts waiting requests in its own order (no --scheduling-policy priority) an error, and"
          " notes a server's queue limit (it turns requests away whatever their place)",
          said("ff", "ERROR", "it says fcfs") and said("s8", "ok", "--scheduling-policy priority")
          and said("qd", "note", "--max-num-queued-reqs"), r.stdout[-900:])
    check("--check: a number or an order given as a shell variable ($SEQS) is a note, not an error (the worker reads the value"
          " the job starts with)", said("vr", "note", "--max-num-seqs, --scheduling-policy as a shell variable")
          and not any(ln.startswith("ERROR") and "model vr:" in ln and "only root can change" not in ln for ln in lines),
          "\n".join(ln for ln in lines if "model vr:" in ln))  # (not run as root: the test's own script is not root's)
    q5 = os.path.join(W, "facts_q5.json")  # users whose lowest QoS are normal, cheap (normal preempts it) and other (neither)
    json.dump({"t": time.time(), "preempts": {"normal": ["cheap", "low", "yawn"], "low": ["cheap", "yawn"], "cheap": ["yawn"],
                                              "other": ["yawn"], "yawn": []},
               "users": {u: {"gpu": {"qos": q, "factor": 1.0, "static": 0.0}} for u, q in (("u1", "normal"), ("u2", "cheap"), ("u3", "other"))},
               "fsterm": {}, "own": {}}, open(q5, "w"))
    json.dump({**json.load(open(os.path.join(W, "check.json"))), "facts": q5, "models": {"m1": {"sbatch": os.path.join(W, "model.sbatch")}}},
              open(os.path.join(W, "q5.json"), "w"))
    code, out = check_says(cfg="q5.json", sacctmgr_qos=GOOD["sacctmgr_qos"].replace("normal|00:00:00|yawn,low,cheap|cluster|",
                                                                                     "normal|00:00:00|yawn,low,cheap|priority|"))
    notes = [ln for ln in out.splitlines() if ln.startswith("note") and "partition gpu:" in ln]
    check("--check notes where a shared server's order may differ from Slurm's among the users' lowest QoS: a pair on different"
          " levels that cannot preempt each other (normal and other; not normal and cheap, nor cheap and other), and a lowest QoS"
          " that preempts by priority (PRIORITY in its own PreemptMode)",
          any("normal and other cannot preempt each other" in ln for ln in notes) and not any("cheap and" in ln and "cannot preempt"
          in ln for ln in notes) and any("QoS normal preempt others of them only" in ln for ln in notes), "\n".join(notes) or out[-600:])
    code, out = check_says(**{"partition.gpu": PG.replace("normal,low,cheap,yawn", "normal,low,cheap,YAWN")})
    check("--check: a partition's AllowQos is matched regardless of case (YAWN lets in yawn), as Slurm does", usable(code, out), out[-600:])
    nodef = os.path.join(W, "nodef.sbatch")
    open(nodef, "w").write(open(SB).read().replace("#SBATCH --partition=gpu ", "#SBATCH --comment=no-partition "))
    json.dump({**json.load(open(os.path.join(W, "check.json"))), "models": {"nd": {"sbatch": nodef}}}, open(os.path.join(W, "nodef.json"), "w"))
    code, out = check_says(cfg="nodef.json", **{"partition.gpu": PG.replace("PartitionName=gpu ", "PartitionName=gpu Default=YES "),
                                                "partition.labonly": "PartitionName=labonly AllowGroups=ALL AllowAccounts=labx QoS=N/A Nodes=n9\n"})
    os.remove(os.path.join(W, "slurm", "partition.labonly"))
    check("--check: a job script that names no partition is checked against the default one only (not another partition its"
          " jobs never go to)", "partition gpu: jobs of the account" in out and "labonly" not in out, out[-600:])
    code, out = check_says(cfg="nodef.json", **{"partition.gpu2": GOOD["partition.gpu2"].replace("PartitionName=gpu2 ", "PartitionName=gpu2 Default=YES ")
                                                .replace("DenyAccounts=labx", "DenyAccounts=service")})
    check("--check: the default partition is the one marked Default=YES, not the first listed (gpu2, which keeps out the account"
          " service, is an error)", any(ln.startswith("ERROR") and "partition gpu2: jobs of the account service" in ln for ln in out.splitlines()),
          out[-600:])
    code, out = check_says(**{"partition.gpu": PG.replace("AllowAccounts=hpc,hpc2,hpc3,service", "AllowAccounts=root")})
    check("--check: a partition whose AllowAccounts names an account above the gateway's (root) lets it in", usable(code, out), out[-600:])
    open(os.path.join(W, "slurm", "assoc_mgr_users"), "w").write("UserName=x(1) DefAcct=hpc\n")
    open(os.path.join(W, "slurm", "partition.gpu"), "w").write(PG.replace("AllowGroups=ALL", "AllowGroups=nosuchgroup"))
    r = subprocess.run([sys.executable, "-m", "yawn_slurm.gateway", "--check", os.path.join(W, "check.json")], env=ENV, cwd=W, capture_output=True, text=True)
    os.remove(os.path.join(W, "slurm", "assoc_mgr_users"))
    open(os.path.join(W, "slurm", "partition.gpu"), "w").write(PG)
    check("--check: when the gateway's default account cannot be read, it says so and checks the rest all the same, the"
          " partitions' AllowGroups too (one that leaves it out is an error; no traceback)",
          r.returncode != 0 and "cannot read" in r.stdout and "MinJobAge" in r.stdout and "Traceback" not in r.stdout + r.stderr
          and "account (none)" not in r.stdout
          and any(ln.startswith("ERROR") and "is in its AllowGroups" in ln for ln in r.stdout.splitlines()),
          (r.stdout + r.stderr)[-600:])
    nogroups = os.path.join(W, "nogroups")  # (a Python that cannot read this account's groups)
    os.makedirs(nogroups, exist_ok=True)
    open(os.path.join(nogroups, "sitecustomize.py"), "w").write(  # (this account not found by name: its groups cannot be read)
        "import os, pwd\nme, real = pwd.getpwuid(os.getuid()).pw_name, pwd.getpwnam\n"
        "def _no(n):\n    if n == me:\n        raise KeyError('not found: ' + n)\n    return real(n)\npwd.getpwnam = _no\n")
    import grp as grpmod0
    open(os.path.join(W, "slurm", "partition.gpu"), "w").write(PG.replace("AllowGroups=ALL", f"AllowGroups={grpmod0.getgrgid(os.getgid()).gr_name}"))
    r = subprocess.run([sys.executable, "-m", "yawn_slurm.gateway", "--check", os.path.join(W, "check.json")], cwd=W, capture_output=True,
                       text=True, env=dict(ENV, PYTHONPATH=nogroups + os.pathsep + ENV["PYTHONPATH"]))
    open(os.path.join(W, "slurm", "partition.gpu"), "w").write(PG)
    lines = r.stdout.splitlines()
    check("--check: when the gateway's groups cannot be read, it says so, and its default account and the partitions' account"
          " lists are checked all the same (no traceback)",
          any(ln.startswith("ERROR") and "partition gpu: cannot read" in ln and "groups" in ln for ln in lines)
          and any(ln.startswith("ok") and "slurmctld knows" in ln for ln in lines)
          and any("jobs of the account service may run there" in ln for ln in lines) and "Traceback" not in r.stdout + r.stderr,
          (r.stdout + r.stderr)[-600:])
    code, out = check_says(**{"partition.gpu": PG.replace("AllowGroups=ALL", f"AllowGroups=no such group,{grpmod0.getgrgid(os.getgid()).gr_name}")})
    check("--check: a partition's AllowGroups naming a group with blanks in its name is read whole (this account, in the next group"
          " named, is in it)", any(ln.startswith("ok") and "partition gpu:" in ln and "is in its AllowGroups" in ln for ln in out.splitlines()),
          out[-600:])
    code, out = check_says(sacctmgr_qos=Q.replace("yawn|00:00:00||cluster|", "yawn|00:00:00||requeue,priority|"))
    check("--check: PRIORITY on the shared job's own QoS is no error (Slurm reads PRIORITY on the preemptor's QoS)", usable(code, out), out[-600:])
    code, out = check_says(scontrol_config=C.replace("PreemptType = preempt/qos", "PreemptType = preempt/none").replace("PreemptMode = REQUEUE", "PreemptMode = OFF")
                           .replace("PrivateData = none", "PrivateData = jobs"))
    lines = out.splitlines()
    check("--check, where Slurm preempts no job: an error that says the cluster has no place that leaves the rest as it is, and"
          " notes the choices with what each changes for everyone (preemption by QoS: which QoS would then preempt whose jobs, as"
          " their Preempt lists say, b1 by a1, cheap by low, normal, low by normal, with how many run now, of the jobs this account"
          " may see where PrivateData hides others'); no command is given as if it were the one to run",
          code != 0 and any(ln.startswith("ERROR") and "Slurm preempts jobs" in ln for ln in lines)
          and any(ln.startswith("note") and "(1) leave it so" in ln for ln in lines)
          and any(ln.startswith("note") and "(2) preemption by partition priority" in ln and "PriorityTier=0" in ln for ln in lines)
          and any(ln.startswith("note") and "(3) preemption by QoS" in ln and "b1 by a1 (0 running now" in ln and "cheap by low, normal"
                  in ln and "low by normal" in ln and "PrivateData hides" in ln for ln in lines)
          and not any(ln.startswith("do") for ln in lines), out[-1500:])
    for what, change, says in [
            ("the cluster's PreemptMode has PRIORITY (the shared job's priority is 1)", {"scontrol_config": C.replace("PreemptMode = REQUEUE", "PreemptMode = REQUEUE,PRIORITY")}, None),
            ("a QoS preempts the shared one only at a higher priority", {"sacctmgr_qos": Q.replace("normal|00:00:00|yawn,low,cheap|cluster|", "normal|00:00:00|yawn,low,cheap|priority,requeue|")}, None),
            ("the shared job's QoS has a UsageFactor other than 0 (the paying account is below everyone)", {"sacctmgr_qos": Q.replace("|0.000000|", "|1.000000|")}, None),
            ("the shared job's QoS has no NoReserve", {"sacctmgr_qos": Q.replace("|NoReserve", "|")}, None),
            ("Slurm does not hold jobs to their association's QoS (AccountingStorageEnforce without qos)",
             {"scontrol_config": C.replace("associations,limits,qos,safe", "associations,limits,safe")}, None),
            ("PreemptParameters=min_exempt_priority above 1", {"scontrol_config": C + "PreemptParameters = min_exempt_priority=100\n"}, None),
            ("WITHIN in the cluster's PreemptMode", {"scontrol_config": C.replace("PreemptMode = REQUEUE", "PreemptMode = REQUEUE,WITHIN")}, None),
            ("the gateway's account may use other QoS too (the one that fits is taken)",
             {"sacctmgr_assoc": A.replace(f"service|{ME}|yawn|", f"service|{ME}|yawn,normal|")}, "the shared jobs go to QoS yawn (the one that fits)"),
            ("others may use the shared job's QoS too (a note: the gateway lets a shared job go when one of theirs waits)",
             {"sacctmgr_assoc": A + "hpc|carol|normal,yawn\n"}, "is open to others too (carol)")]:
        code, out = check_says(**change)
        check(f"--check: {what} is no error" + (f" ({says})" if says else ""), usable(code, out) and (says is None or says in out), out[-700:])

    def with_place(place, name):
        json.dump({**json.load(open(os.path.join(W, "check.json"))), "place": place}, open(os.path.join(W, name), "w"))
    with_place("idle", "idle.json")
    with_place("normal", "normalplace.json")
    with_place("gpu", "gpuplace.json")
    with_place("idle2", "idle2.json")
    code_x, out_x = check_says(cfg="idle.json")  # (no QoS idle)
    code_u, out_u = check_says(cfg="normalplace.json")  # (normal: the account may not use it, and it preempts others)
    check("--check: a place the config names (\"place\") that does not exist is an error; one the account may not use is an"
          " error with the one line that lets it use it, and so is each reason it would not keep the shared jobs behind everyone",
          any(ln.startswith("ERROR") and "Slurm knows no QoS idle" in ln for ln in out_x.splitlines())
          and any(ln.startswith("ERROR") and f"the account {ME} may use QoS normal: the account {ME} may not use QoS normal" in ln
                  for ln in out_u.splitlines()) and f"do    sacctmgr -i modify user where name={ME} set qos+=normal" in out_u
          and any(ln.startswith("ERROR") and "QoS normal keeps the shared jobs behind everyone: QoS normal preempts" in ln
                  for ln in out_u.splitlines()), f"{out_x[-300:]}\n{out_u[-700:]}")
    code2, out2 = check_says(sacctmgr_assoc=A.replace(f"service|{ME}|yawn|", f"service|{ME}|normal|"))
    lines2 = out2.splitlines()
    check("--check: the place is taken from the QoS the gateway's account may use; where none of them does, it says why each"
          " does not, and gives the one line that lets it use the one that would (yawn), not a new QoS",
          code2 != 0 and any(ln.startswith("ERROR") and "normal: QoS normal preempts" in ln and "these would keep them behind everyone: yawn"
                             in ln for ln in lines2) and f"do    sacctmgr -i modify user where name={ME} set qos+=yawn" in out2
          and "(any one of these)" not in out2 and "sacctmgr -i add qos" not in out2, out2[-900:])
    code, out = check_says(sacctmgr_qos=Q.replace("other|00:00:00|yawn|", "other|00:00:00||"), sacctmgr_assoc=A.replace("|" * 13 + "0\n", "|" * 13 + "5\n", 1))
    lines = out.splitlines()
    check("--check: where no QoS of the cluster can be the place, it gives the lightest commands that make one (a new QoS that every"
          " QoS on those GPUs may preempt, the account allowed it, and the partitions that list AllowQos told), with what they"
          " change; and the line that puts the paying account below root with Fairshare 0",
          code != 0 and "do    sacctmgr -i add qos yawn-shared" in out
          and any(ln.startswith("do") and "set preempt+=yawn-shared" in ln and "other" in ln for ln in lines)
          and f"do    sacctmgr -i modify user where name={ME} set qos+=yawn-shared" in out
          and "do    in slurm.conf, let partition gpu allow QoS yawn-shared (AllowQos)" in out and "let partition gpu2" not in out
          and any(ln.startswith("note") and "changes no other job's preemption" in ln for ln in lines)
          and "do    sacctmgr -i modify account where name=service set parent=root fairshare=0" in out, out[-1500:])
    PP = C.replace("preempt/qos", "preempt/partition_prio")
    idle_p = "PartitionName=idle AllowGroups=ALL AllowAccounts=ALL QoS=N/A Nodes=n1,n2 PriorityTier=0 PreemptMode=CANCEL GraceTime=0\n"
    code, out = check_says(scontrol_config=PP, **{"partition.idle": idle_p})
    code_g, out_g = check_says(cfg="gpuplace.json", scontrol_config=PP, **{"partition.idle": idle_p})
    code_s, out_s = check_says(scontrol_config=PP, **{"partition.idle": idle_p.replace("PreemptMode=CANCEL", "PreemptMode=SUSPEND").replace("GraceTime=0", "GraceTime=30")})
    code_l, out_l = check_says(scontrol_config=PP, **{"partition.idle": idle_p.replace("PriorityTier=0", "PriorityTier=1")})
    os.remove(os.path.join(W, "slurm", "partition.idle"))
    two_p = {"partition.idle1": idle_p.replace("idle", "idle1"), "partition.idle2": idle_p.replace("idle", "idle2").replace("n1,n2", "n3,n4"),
             "partition.gpu": PG.replace("Nodes=n1", "Nodes=n1,n3"), "partition.gpux": GOOD["partition.gpux"].replace("Nodes=n1", "Nodes=n1,n3"),
             "partition.gpu2": GOOD["partition.gpu2"].replace("Nodes=n2", "Nodes=n2,n4")}  # (each shares nodes with each model's partition)
    code_2, out_2 = check_says(scontrol_config=PP, **two_p)
    code_n, out_n = check_says(cfg="idle2.json", scontrol_config=PP, **two_p)
    for f_ in ("partition.idle1", "partition.idle2"):
        os.remove(os.path.join(W, "slurm", f_))
    cpu_p = {"partition.cpu0": idle_p.replace("idle", "cpu0").replace("n1,n2", "c1"),  # (below a partition of CPU nodes alone)
             "partition.cpu1": "PartitionName=cpu1 AllowGroups=ALL AllowAccounts=ALL QoS=N/A Nodes=c1\n"}
    code_c, out_c = check_says(scontrol_config=PP, **cpu_p)
    for f_ in cpu_p:
        os.remove(os.path.join(W, "slurm", f_))
    code_z, out_z = check_says(scontrol_config=PP, **{"partition.gpu": PG.rstrip("\n") + " PriorityTier=0\n",
                                                      "partition.gpux": GOOD["partition.gpux"].rstrip("\n") + " PriorityTier=0\n"})
    check("--check, where Slurm preempts by partition priority: a partition below every other on its nodes, preempted by ending"
          " its jobs at once, is the place (others in it: a note); one named that others on its nodes cannot preempt is an error;"
          " a partition that suspends, or has a GraceTime, or shares a tier, is no place; two that would do (on nodes of their own)"
          " are an error until the config names one; with none, the lightest line for slurm.conf"
          " (a partition below the others), or, where the lowest tier is 0 already, that none can be put below without changing"
          " the order for everyone",
          usable(code, out) and "the shared jobs go to partition idle (the one that fits)" in out and "partition idle is open to others too (every account)" in out
          and any(ln.startswith("ERROR") and "partition gpu keeps the shared jobs behind everyone" in ln and "gpux" in ln for ln in out_g.splitlines())
          and any(ln.startswith("ERROR") and "idle: partition idle: it is preempted by SUSPEND" in ln for ln in out_s.splitlines())
          and any(ln.startswith("ERROR") and "idle: partition(s) gpu, gpu2, gpux share its nodes" in ln for ln in out_l.splitlines())
          and any(ln.startswith("ERROR") and "one place for the shared jobs" in ln and "idle1, idle2" in ln and "\"place\"" in ln
                  for ln in out_2.splitlines()) and usable(code_n, out_n) and "the shared jobs go to partition idle2, " in out_n
          and "do    in slurm.conf: PartitionName=yawn Nodes=n1,n2 PriorityTier=0 PreemptMode=CANCEL AllowAccounts=service" in out_l
          and any(ln.startswith("note") and "lowest PriorityTier is 0" in ln for ln in out_z.splitlines()),
          f"{out[-400:]}\n{out_g[-400:]}\n{out_s[-400:]}\n{out_l[-600:]}\n{out_2[-400:]}\n{out_n[-300:]}\n{out_z[-400:]}")
    check("--check, where Slurm preempts by partition priority: a partition below every other on its nodes that shares no node"
          " with a model's partition is no place (the shared jobs would go there, and Slurm would not start them)",
          code_c != 0 and "the shared jobs go to partition cpu0" not in out_c
          and any(ln.startswith("ERROR") and "cpu0: partition cpu0 has none of the nodes of partition gpu" in ln for ln in out_c.splitlines()),
          out_c[-800:])
    lineage_only = "".join(ln + "\n" for ln in A.splitlines() if ln.split("|")[:2] == ["service", ME])  # (as_mysql_assoc.c)
    under_hpc = A.replace("service||yawn||gres/gpu=4|", "service||yawn||gres/gpu=4|||hpc")
    for assoc, lists, kind, what in [
            (A, "AllowAccounts=nosuch", "ok", "an AllowAccounts naming no account Slurm knows lets everyone in (read_config.c)"),
            (A, "DenyAccounts=hpc", "ok", "a DenyAccounts naming an account it is not under lets it in"),
            (under_hpc, "AllowAccounts=hpc,hpc2,hpc3", "ok", "an AllowAccounts naming an account above it lets it in"),
            (under_hpc, "DenyAccounts=hpc", "ERROR", "a DenyAccounts naming an account above it keeps it out (partition_mgr.c)"),
            (lineage_only, "AllowAccounts=hpc,hpc2,hpc3,service", "ok", "where slurmdbd shows this user only their own association"
             " (PrivateData=users), an AllowAccounts naming the account itself still lets it in"),
            (lineage_only, "AllowAccounts=hpc,hpc2,hpc3", "note", "where only their own association is shown, an AllowAccounts"
             " naming other accounts may name one above it: not known"),
            (lineage_only, "DenyAccounts=hpc", "note", "where only their own association is shown, a DenyAccounts naming other"
             " accounts may name one above it: not known")]:
        code, out = check_says(sacctmgr_assoc=assoc, **{"partition.gpu": PG.replace("AllowAccounts=hpc,hpc2,hpc3,service", lists)})
        said = [ln for ln in out.splitlines() if "partition gpu: jobs of the account service may run there" in ln]
        check(f"--check: {what} ({lists}: {kind})", len(said) == 1 and said[0].startswith(kind), "\n".join(said) or out[-600:])
    coordinator = lineage_only + "service||yawn||gres/gpu=4|\nservice|alice|normal|\n"  # (as_mysql_assoc.c: their accounts' too)
    code, out = check_says(sacctmgr_assoc=coordinator, **{"partition.gpu": PG.replace("AllowAccounts=hpc,hpc2,hpc3,service", "AllowAccounts=hpc,hpc2,hpc3")})
    said = [ln for ln in out.splitlines() if "partition gpu: jobs of the account service may run there" in ln]
    check("--check: where this user coordinates their account (PrivateData=users shows them the account's other users, not the"
          " accounts above it), it still says other users' associations are not all shown, and the account lists are not known",
          any(ln.startswith("ERROR") and "other users' associations can be read here" in ln for ln in out.splitlines())
          and len(said) == 1 and said[0].startswith("note"), "\n".join(said) or out[-600:])
    open(os.path.join(W, "slurm", "assoc_mgr_users"), "w").write("Current Association Manager state\n\nNo users currently cached in Slurm.\n")
    code, out = check_says()  # (slurmdbd has the association, slurmctld not yet)
    os.remove(os.path.join(W, "slurm", "assoc_mgr_users"))
    check("--check: when slurmctld has no record of the gateway's account yet (no association, or not yet sent by slurmdbd),"
          " it says so, and does not judge the partitions' account lists by an account it does not have (their AllowGroups,"
          " from the account's Unix groups, still)", any(ln.startswith("ERROR") and "slurmctld knows" in ln for ln in out.splitlines())
          and "jobs of the account (none)" not in out and "is in its AllowGroups" in out, out[-600:])
    code, out = check_says(sacctmgr_assoc=lineage_only)
    check("--check: where only this account's associations are shown (PrivateData in slurmdbd.conf), it says the three checks on"
          " other users' associations could not be made, and does not call them fine",
          any(ln.startswith("ERROR") and "other users' associations can be read here" in ln for ln in out.splitlines())
          and any(ln.startswith("note") and "an administrator can look" in ln for ln in out.splitlines())
          and not any(ln.startswith("ok") and ("nobody else may use it" in ln or "partition alone" in ln or "shared with others" in ln)
                      for ln in out.splitlines()), out[-800:])
    code, out = check_says(scontrol_config=C + "CompleteWait = 20 sec\n")
    check("--check: where Slurm starts no job while one completes (CompleteWait), it notes that each preemption of a shared job"
          " may hold everyone's jobs back that long, and does not call it an error",
          any(ln.startswith("note") and "CompleteWait=20" in ln and "KillWait=30" in ln for ln in out.splitlines())
          and not any(ln.startswith("ERROR") and "CompleteWait" in ln for ln in out.splitlines()), out[-600:])
    code, out = check_says(scontrol_config=C + "SlurmctldParameters = enable_configless,rl_enable,rl_refill_rate=5\n")
    rl = [ln for ln in out.splitlines() if ln.startswith("note") and "rl_enable" in ln]
    check("--check: where slurmctld limits RPC rates (rl_enable), it notes that a settling run then takes longer, with the limit"
          " read from the settings (30 at once by default, then 5 every 1 s as set here), how to raise it, and that SlurmUser and"
          " root are not limited", len(rl) == 1 and "30 requests at once, then 5 every 1 s" in rl[0] and "Raise rl_bucket_size"
          in rl[0] and "SlurmUser and root are not limited" in rl[0], "\n".join(rl) or out[-600:])
    code, out = check_says(scontrol_config=C + "AccountingStoreFlags = job_comment,job_env\n")
    code2, out2 = check_says()
    check("--check notes where the accounting records jobs' environments (AccountingStoreFlags with job_env): who can read them,"
          " and that a token there lets one register in a shared job's place and get every user's requests for its model",
          any(ln.startswith("note") and "job_env" in ln and "every user's requests for that model" in ln and "Operators" in ln
              for ln in out.splitlines()) and "job_env" not in out2, out[-700:])
    good_facts = open(FACTS).read()
    json.dump({**json.loads(good_facts), "settled": {"t": time.time(), "why": "Slurm's fair-share is not reproduced since 12:00:00",
                                                     "usage_t": time.time(), "site_own": None, "waiting": True, "stage": "write"}}, open(FACTS, "w"))
    code, out = check_says()
    open(FACTS, "w").write(good_facts)
    check("--check: a settling role that waits for Slurm's next priority cycle is noted, not called an error",
          any(ln.startswith("note") and "waits" in ln for ln in out.splitlines()) and "ERROR the settling role settled" not in out, out[-600:])
    json.dump({**json.loads(good_facts), "settled": {"t": time.time(), "why": "the fair-share Slurm computes is not reproduced",
                                                     "usage_t": time.time() - 3600, "site_own": 2, "stage": "write"}}, open(FACTS, "w"))
    code, out = check_says()
    open(FACTS, "w").write(good_facts)
    json.dump({**json.loads(good_facts), "settled": {"t": time.time(), "why": "the fair-share Slurm computes is not reproduced",
                                                     "usage_t": time.time(), "site_own": None, "reset": True, "stage": "write"}}, open(FACTS, "w"))
    code_r, out_r = check_says()
    open(FACTS, "w").write(good_facts)
    check("--check: when the settling role set the values it wrote back to 0, it says the gateway sends no request to the shared"
          " models until it settles again", code_r != 0 and any(ln.startswith("ERROR") and "settled at its last run" in ln
          and "no request to the shared models" in ln for ln in out_r.splitlines()), out_r[-600:])
    check("--check: when the settling role's last run did not settle, or found the gateway's usage file an hour old, it says so"
          " (use is recorded, but does not count in Slurm); jobs with the site's own SiteFactor are noted",
          code != 0 and any(ln.startswith("ERROR") and "settled at its last run" in ln and "not reproduced" in ln for ln in out.splitlines())
          and any(ln.startswith("ERROR") and "usage file lately" in ln for ln in out.splitlines()) and "2 waiting job(s)" in out, out[-800:])
    json.dump({**json.loads(good_facts), "t": time.time() - 3600}, open(FACTS, "w"))  # written just now, read an hour ago
    code, out = check_says()
    open(FACTS, "w").write(good_facts)
    check("--check: facts read from Slurm an hour ago are an error (is its schedule running, does Slurm answer it?), though the"
          " file was written just now (a run Slurm does not fully answer rewrites only the users' own jobs)",
          code != 0 and any(ln.startswith("ERROR") and "read the facts from Slurm lately" in ln for ln in out.splitlines()), out[-600:])
    sbw = os.path.join(W, "model.sbatch")
    os.chmod(sbw, 0o646)
    try:
        code, out = check_says()
    finally:
        os.chmod(sbw, 0o644)
    json.dump({**json.load(open(os.path.join(W, "check.json"))), "models": {"gone": {"sbatch": os.path.join(W, "gone.sbatch")}}},
              open(os.path.join(W, "gone.json"), "w"))
    code_g, out_g = check_says(cfg="gone.json")
    check("--check: a job script that is not there is said to be missing, not to be root's alone",
          code_g != 0 and "gone.sbatch not found" in out_g and "model gone: only root" not in out_g, out_g[-400:])
    check("--check: a job script others may change is an error (llm-up runs it as the user)",
          code != 0 and any(ln.startswith("ERROR") and "only root can change its job script" in ln and "may be changed by others" in ln
                            for ln in out.splitlines()), out[-600:])
    code, out = check_says(scontrol_config=C.replace("PriorityFlags = \n", "PriorityFlags = INCR_ONLY\n"))
    check("--check: PriorityFlags=INCR_ONLY is an error (Slurm then never lowers a waiting job's priority for its user's own use,"
          " while the settled use lowers it at once)", code != 0 and any(ln.startswith("ERROR") and "INCR_ONLY" in ln for ln in out.splitlines()),
          out[-600:])
    code, out = check_says(sacctmgr_qos=Q.replace("low|00:00:00|yawn,cheap|", "low|00:02:00|yawn,cheap|"))
    check("--check: a GraceTime on a user's lowest QoS is no error (a request that does not say how long uses spare time, and"
          " takes only its order and rate from that QoS)", not any(ln.startswith("ERROR") and "GraceTime" in ln for ln in out.splitlines()),
          out[-500:])
    code, out = check_says(sacctmgr_qos=Q.replace("|0.000000||", "|0.000000|00:00:00|"),
                           scontrol_config=C.replace("PreemptExemptTime = 00:00:00", "PreemptExemptTime = 00:05:00"))
    check("--check: the shared job's QoS saying an exemption time of 0 is what Slurm takes, before the cluster's 5 minutes (no error)",
          not any(ln.startswith("ERROR") and "PreemptExemptTime" in ln for ln in out.splitlines()), out[-500:])
    code, out = check_says(scontrol_config=C.replace("PrivateData = none", "PrivateData = jobs,usage,users,accounts"))
    check("--check: with a settling role, Slurm hiding everyone's jobs, usage, users and accounts from the gateway is no error"
          " (the settling role reads them)", not any(ln.startswith("ERROR") and "PrivateData" in ln for ln in out.splitlines())
          and "the gateway can see other users'" not in out, out[-600:])
    code, out = check_says(cfg="self.json")
    check("--check: PrivateData none and no settling role: the gateway reading the facts itself is no error of its own",
          not any(ln.startswith("ERROR") and "PrivateData" in ln for ln in out.splitlines()), out[-600:])
    slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"].replace(f"service|{ME}|yawn|\n", ""))  # read when the gateway starts
    fresh_facts()  # (as the settling role read them)
    gw = start_gateway()
    time.sleep(1.5)
    try:
        # ---- who: the kernel vouches for the caller of llm-key ----
        out = tool("llm-key")
        check("llm-key: no key for a user Slurm does not know (their use could not be charged)", "no Slurm association" in out, out)
        slurm_settings()
        t0 = time.time()
        while "no Slurm association" in tool("llm-key") and time.time() - t0 < 20:  # read again within 12 polls
            time.sleep(1)
        check("llm-key: a user Slurm comes to know gets a key once the gateway reads who may use the models again (12 polls)",
              time.time() - t0 < 20, f"{time.time() - t0:.0f} s")
        t0 = time.time()
        while "keep the shared jobs behind everyone again" not in gwlog() and time.time() - t0 < 20:  # (the same reading)
            time.sleep(0.5)
        check("the gateway's account without its association yet, no shared job is started (it may use no QoS, so the shared jobs'"
              " place does not hold); with it, the gateway says so and starts them",
              "would not take the shared jobs' GPUs back at once (a QoS for the shared jobs" in gwlog() and "behind everyone again" in gwlog(),
              gwlog()[-600:])
        k1, k2 = tool("llm-key").strip(), tool("llm-key").strip()
        keys = json.load(open(os.path.join(W, "keys.json")))
        check("llm-key: a key for the calling user, the same key on the second ask", k1.startswith("yawn-") and k1 == k2 and keys.get(k1) == ME, f"{k1} {k2}")
        check("no key -> 401", req("m1", key=None)[0] == 401)

        # ---- when: a cold start is held open and answered, not refused ----
        t0 = time.time()
        code, _, b = req("m1", key=k1)
        dt = time.time() - t0
        check("cold start: the request is held and answered (no 503)", code == 200 and dt >= 3, f"{code} {dt:.1f}s {b[:100]}")
        check("record: the request is logged under the user the key belongs to", ledger()[-1]["user"] == ME, str(ledger()[-1]))
        time.sleep(7)  # usage is saved every few polls
        check("keys, request log and job state are readable by this account only; usage by its group too (the settling role reads"
              " it), though the gateway runs with umask 077",
              [mode(f) for f in ("keys.json", "ledger.jsonl", "job.secret", "usage.json")] == ["0o600"] * 3 + ["0o640"],
              str([mode(f) for f in ("keys.json", "ledger.jsonl", "job.secret", "usage.json")]))

        # ---- the shared job's place: the QoS the site has, behind everyone (nice), for a time at most ----
        sj = json.load(open(os.path.join(W, "slurm", f"job.{job_of('m1')[0]}")))
        check("the shared job goes to the place found in Slurm's settings (QoS yawn here), with the largest nice a user may give"
              " (its priority is then 1), a time limit (60 minutes by default), and not requeued",
              sj["qos"] == "yawn" and sj["nice"] == "2147483645" and sj["limit"] == "60" and sj["requeue"] is False, str(sj))
        wait_ok("lx")
        lx_job = job_of("lx")[0]
        sq_dir = os.path.join(W, "slurm", "squeue_args")  # (what each squeue is given, as anyone on the host sees it)
        os.makedirs(sq_dir, exist_ok=True)
        time.sleep(2.5)  # (a shared job runs: the gateway looks at the jobs waiting in its place at each poll)
        pending_calls = [json.load(open(os.path.join(sq_dir, f_))) for f_ in os.listdir(sq_dir)]
        shutil.rmtree(sq_dir)
        pending_calls = [c_ for c_ in pending_calls if "PENDING" in c_["args"]]
        open(os.path.join(W, "slurm", "pend"), "w").write("3600")
        theirs = subprocess.run(FS + ["sbatch", "--parsable", "-J", "carols-work", "--qos=yawn", "-p", "gpu2", "--gres=gpu:1", os.path.join(W, "bin", "sleep.sh")],
                                env=dict(ENV, FAKESLURM_USER="carol"), capture_output=True, text=True).stdout.strip()
        os.remove(os.path.join(W, "slurm", "pend"))
        time.sleep(2.5)
        kept_none = job_of("lx") and job_of("lx")[0] == lx_job  # (not looked at yet: reason None)
        t_r = time.time()
        fs("reason", theirs, "Resources")  # Slurm: it waits for GPUs, in the shared jobs' QoS, where they do not preempt it
        while job_of("lx") is not None and time.time() - t_r < 10:
            time.sleep(0.2)
        let_go = job_of("lx") is None
        said_go = f"lx: cancelled job {lx_job} (job {theirs} of another user waits for GPUs in QoS yawn" in gwlog()
        others_kept = all(job_of(n_) for n_ in ("m1",))  # (on n1: not where carol's job waits)
        n_lx = gwlog().count("lx: submitted job")
        code_l, _, b_l = req("lx")  # while theirs waits, no new shared job is asked for (it would be let go again)
        time.sleep(2)
        none_new = gwlog().count("lx: submitted job") == n_lx
        fs("scancel", theirs)
        code_b, _, _ = wait_ok("lx", limit=30)  # theirs no longer waits: a new one
        check("someone else's job that waits for GPUs in the shared jobs' own QoS (where Slurm does not preempt them) gets a running"
              " shared job let go within a few polls, and the log says so; one not looked at by Slurm yet does not; while it"
              " waits, no new shared job of that model is asked for (it would be let go again), and the reply says why; once it no"
              " longer waits, a new one is; a shared job on other nodes is kept. The waiting jobs are read with squeue's format,"
              " and an end mark new at every call, in its environment",
              kept_none and let_go and said_go and time.time() - t_r < 30 and code_l == 503 and "model_waiting" in b_l
              and f"cancelled for job {theirs}" in b_l and none_new and code_b == 200 and others_kept and pending_calls
              and all("-o" not in c_["args"] and re.fullmatch(r"JobArrayId:0\|,UserName:0\|,QOS:0\|,Partition:0\|,tres-per-node:0\|,"
                                                              r"tres-per-job:0\|,tres-per-task:0\|,tres-per-socket:0\|,Reason:0\|[0-9a-f]{16}",
                                                              c_["format"]) for c_ in pending_calls)
              and len({c_["format"] for c_ in pending_calls}) == len(pending_calls),
              f"{kept_none} {let_go} {said_go} {code_l} {b_l[:300]} {none_new} {code_b} {pending_calls[:3]} {gwlog()[-400:]}")

        def waits(user, *opts):  # a job of another user in the shared jobs' QoS that waits for GPUs (Slurm's reason Resources)
            open(os.path.join(W, "slurm", "pend"), "w").write("3600")
            jid = subprocess.run(FS + ["sbatch", "--parsable", "-J", user + "s-work", "--qos=yawn", *opts, os.path.join(W, "bin", "sleep.sh")],
                                 env=dict(ENV, FAKESLURM_USER=user), capture_output=True, text=True).stdout.strip()
            os.remove(os.path.join(W, "slurm", "pend"))
            fs("reason", jid, "Resources")
            return jid
        wait_ok("m1")
        lx_job, m1_job = job_of("lx")[0], job_of("m1")[0]
        cpu_only = waits("dora", "-p", "gpu2")
        time.sleep(3)
        cpu_kept = job_of("lx") is not None and job_of("lx")[0] == lx_job and "cancelled job " + lx_job not in gwlog()
        fs("scancel", cpu_only)
        open(os.path.join(W, "slurm", "partition.hid"), "w").write("PartitionName=hid Hidden=YES AllowGroups=ALL QoS=N/A Nodes=n2\n")
        hid = waits("dora", "-p", "hid", "--gpus=1")  # (asks for GPUs per job, in a partition squeue shows only with -a)
        t_h = time.time()
        while f"cancelled job {lx_job} (job {hid} of another user" not in gwlog() and time.time() - t_h < 10:
            time.sleep(0.2)
        hid_go = f"cancelled job {lx_job} (job {hid} of another user" in gwlog()
        fs("scancel", hid)
        os.remove(os.path.join(W, "slurm", "partition.hid"))
        check("a job of another user waiting in the shared jobs' place that asks for no GPU gets no shared job let go; one that asks"
              " for GPUs per job (--gpus) does, also in a partition hidden from the gateway's account (squeue -a)",
              cpu_kept and hid_go, f"{cpu_kept} {hid_go} {gwlog()[-600:]}")
        code_x, _, _ = wait_ok("lx", limit=30)
        lx_job, m1_job = job_of("lx")[0], job_of("m1")[0]
        open(os.path.join(W, "slurm", "linger"), "w").write("4")  # (the one let go leaves Slurm after a few polls)
        both = waits("erin", "-p", "gpu,gpu2", "--gres=gpu:1")  # (could use the node of either)
        t_b = time.time()
        while not all(f"cancelled job {j_} (job {both} of another user" in gwlog() for j_ in (lx_job, m1_job)) and time.time() - t_b < 20:
            time.sleep(0.2)
        gone = [int(j_) for j_ in re.findall(r"cancelled job (\d+) \(job " + both + " of another user", gwlog())]
        rec = [json.load(open(os.path.join(W, "slurm", f"job.{j_}"))) for j_ in gone]
        at = [os.path.getmtime(os.path.join(W, "slurm", f"cancel.{j_}")) for j_ in gone]
        one_by_one = len(gone) >= 2 and all(at[i_ + 1] >= rec[i_].get("ended", float("inf")) for i_ in range(len(gone) - 1))
        os.remove(os.path.join(W, "slurm", "linger"))
        fs("scancel", both)
        code_m, _, _ = wait_ok("m1", limit=30)
        code_x2, _, _ = wait_ok("lx", limit=30)
        check("for a job of another user waiting in the shared jobs' place, one shared job is let go at a time: another (here on the"
              " other node it could use) only once the one let go before has left Slurm and it still waits",
              code_x == 200 and one_by_one and {str(g_) for g_ in gone} >= {lx_job, m1_job} and code_m == 200 and code_x2 == 200,
              f"{code_x} {gone} {[r_.get('ended') for r_ in rec]} {at} {code_m} {code_x2} {gwlog()[-600:]}")

        # ---- no way around the gateway, on any path (the model server itself only guards /v1) ----
        wp = worker_port("m1: job \\d+ is ready")
        direct = [req("m1", key=None, port=wp)[0], req("m1", key=None, port=wp, path="/invocations")[0],
                  req("m1", key="wrong", port=wp, path="/invocations")[0], req("m1", key=k1, port=wp)[0]]
        check("the job's worker refuses everything without its secret, /invocations included", wp and direct == [401] * 4, f"{wp} {direct}")

        # ---- Slurm trouble must not hurt a model that is up ----
        n0 = int(fs("count"))
        fs("failsqueue", "on")
        time.sleep(2.5)
        codes = [req("m1", key=k1)[0] for _ in range(3)]
        fs("failsqueue", "off")
        check("squeue fails: the running model still answers, no second sbatch", codes == [200, 200, 200] and int(fs("count")) == n0,
              f"{codes} sbatch+{int(fs('count')) - n0}")
        fs("slowsqueue", "4")
        time.sleep(1.5)
        t0 = time.time()
        codes = [req("m1")[0] for _ in range(5)]
        dt = time.time() - t0
        fs("slowsqueue", "off")
        check("squeue is slow: requests to the running model are not slowed down", codes == [200] * 5 and dt < 4, f"{codes} {dt:.1f}s")
        fs("failsbatch", "on")
        code, _, b = req("sb")
        fs("failsbatch", "off")
        check("sbatch fails: a clear 503, not a dropped connection", code == 503 and "model_failed" in b, f"{code} {b[:120]}")
        time.sleep(5)

        # ---- when: Slurm keeps the job waiting -> 503 with Slurm's reason and a short Retry-After ----
        fs("busy", "on")
        code, h, b = req("m2")
        check("cluster busy: 503, Retry-After <= 60, and the way out is named",
              code == 503 and 0 < int(h.get("Retry-After", 999)) <= 60 and "llm-up m2" in b, f"{code} {h.get('Retry-After')} {b[:160]}")
        time.sleep(2)  # Slurm has looked at the job: it says why it waits, and when it expects to start it
        code, h_q, b = req("m2")
        check("cluster busy: Slurm's estimate of when the job starts is passed on (as squeue --start shows it for one's own job)",
              code == 503 and "Slurm expects about" in b, f"{code} {b[:200]}")
        jid = job_of("m2")[0]
        fs("reason", jid, "job", "requeued", "in", "held", "state")
        time.sleep(1.5)
        code, h_held, b = req("m2")
        check("held job: says it is on hold, not that the GPUs are busy", code == 503 and "model_held" in b and "in use" not in b, b[:200])
        check("a reply the same request would get soon after too (model_held) says x-should-retry: false (OpenAI's SDKs then do"
              " not send it again at once); one that may soon change (model_queued) does not",
              {k.lower(): v for k, v in h_held.items()}.get("x-should-retry") == "false"
              and "x-should-retry" not in {k.lower() for k in h_q}, f"{h_held} | {h_q}")
        fs("reason", jid, "None")
        fs("state", jid, "REQUEUE_HOLD")
        time.sleep(1.5)
        code, _, b = req("m2")
        fs("state", jid, "PENDING")
        check("a job in a held state (REQUEUE_HOLD) is said to be held, not waiting for busy GPUs", code == 503 and "model_held" in b, b[:200])
        fs("reason", jid, "ReqNodeNotAvail,", "Reserved", "for", "maintenance")
        time.sleep(1.5)
        code, _, b = req("m2")
        check("other reasons: Slurm's reason is passed on", code == 503 and "model_waiting" in b and "maintenance" in b, b[:200])
        fs("release", jid)
        fs("busy", "off")

        # ---- order: no caps; requests whose users have the same priority go in the order they came, as jobs do ----
        wait_ok("q", key=k1)  # warm up as someone else, so alice and bob start from zero
        t0 = time.time()
        done = []
        ts = [threading.Thread(target=lambda i=i: (req("q"), done.append(("alice", i, time.time() - t0)))) for i in range(6)]
        [t.start() for t in ts]
        time.sleep(1.0)
        tb = threading.Thread(target=lambda: (req("q", key="k-bob"), done.append(("bob", 0, time.time() - t0))))
        tb.start()
        [t.join() for t in ts + [tb]]
        a_times = sorted(d[2] for d in done if d[0] == "alice")
        b_time = [d[2] for d in done if d[0] == "bob"][0]
        check("alone, one user fills every slot (6 x 1 s on 2 slots in about 3-4 s)", a_times[-1] < 5.0, f"{a_times}")
        check("the same priority: the one who came later waits for those who came first (no rule of Slurm's puts them ahead)",
              b_time > a_times[-1], f"bob {b_time:.2f} alice {['%.2f' % x for x in a_times]}")
        time.sleep(3)  # idle: must not add usage
        recs = [r for r in ledger() if r["model"] == "q" and r.get("billed") is not None][-7:]
        billed = {u: sum(r["billed"] for r in recs if r["user"] == u) for u in ("alice", "bob")}
        check("usage: total booked = busy time, not slots x time; idle time is booked to nobody",
              0.75 < sum(billed.values()) / max(a_times[-1], b_time) < 1.25, f"booked {sum(billed.values()):.2f} busy {max(a_times[-1], b_time):.2f}")
        check("usage: the heavy user is booked more", billed["alice"] > 2 * billed["bob"] > 0, str(billed))

        # one user cannot fill the gateway: beyond max_waiting_per_user (8) they get 429, counted over all models; others are served
        wait_ok("s1")
        flood = []
        ts = [threading.Thread(target=lambda n=n: flood.append(req(n)[0])) for n in ["q", "s1"] * 7]  # 3 slots, 11 would wait
        [t.start() for t in ts]
        time.sleep(0.5)
        bob = req("q", key="k-bob")[0]
        [t.join() for t in ts]
        check("one user's flood over two models: the excess gets 429 (one count for all models), another user is still served",
              flood.count(429) >= 2 and flood.count(200) >= 8 and bob == 200,
              f"{sorted(flood)} bob={bob}")

        # ---- yielding: preemption, requeue, and a job that goes away while requests wait ----
        wait_ok("m2")
        out = {}
        t = threading.Thread(target=lambda: out.update(r=req("m2", stream=True)))
        t.start()
        time.sleep(1.5)
        jid = job_of("m2")[0]
        fs("preempt", jid)
        t.join()
        last = [r for r in ledger() if r["model"] == "m2" and r.get("stream")][-1]
        check("preempted mid-stream, with more left than KillWait -> model_interrupted, logged as interrupted, the part used is booked",
              "model_interrupted" in out["r"][2] and last["status"] == "interrupted" and last["billed"] > 0, str(last))
        code, _, b = wait_ok("m2", limit=40)
        check("after preemption: a new job answers (the gateway's jobs are not requeued: one would not start again for about two"
              " minutes)", code == 200 and job_of("m2") and job_of("m2")[0] != jid, f"{code} {job_of('m2')} {jid} {b[:80]}")
        # while Slurm is stopping the job, a new request gets a new job at once: the stopped one ends (it is not requeued)
        open(os.path.join(W, "slurm", "killwait"), "w").write("6")  # the stopping takes a while
        t = threading.Thread(target=lambda: out.update(r=req("m2", stream=True)))
        t.start()
        time.sleep(1.5)
        old = (job_of("m2") or [""])[0]
        fs("preempt", old)
        time.sleep(0.8)  # its worker has told the gateway
        n0 = int(fs("count"))
        t2 = threading.Thread(target=lambda: out.update(n=req("m2")))
        t2.start()
        time.sleep(1.5)
        asked, old_state = int(fs("count")) - n0, fs("squeue", "-h", "-t", "all", "-j", old, "-o", "%T")
        t2.join()
        t.join()
        os.remove(os.path.join(W, "slurm", "killwait"))
        check("while Slurm stops the job, a request gets a new job at once (not once the old one is gone) and is answered",
              asked == 1 and old_state == "COMPLETING" and out["n"][0] == 200, f"asked={asked} old={old_state} {out['n'][0]} {out['n'][2][:120]}")
        # requests already running are finished when Slurm stops the job: the worker waits as long as the server's
        # --shutdown-timeout (20 s in the job script). KillWait is 10 s here and the answer needs about 7.5 s more:
        # a worker that waited a fixed 5 s would cut it
        wait_ok("dr", limit=25)
        wait_ok("m2", limit=25)
        open(os.path.join(W, "slurm", "killwait"), "w").write("10")
        n_dr, n_m2 = (len([r for r in ledger() if r["model"] == m_]) for m_ in ("dr", "m2"))
        ts = [threading.Thread(target=lambda: out.update(d=req("dr"))), threading.Thread(target=lambda: out.update(d2=req("dr", key="k-bob"))),
              threading.Thread(target=lambda: out.update(o=req("m2", key="k-bob")))]  # m2: another job, answering 6 s
        for t in ts:
            t.start()
        time.sleep(0.5)
        fs("preempt", (job_of("dr") or [""])[0])
        for t in ts:
            t.join()
        os.remove(os.path.join(W, "slurm", "killwait"))
        recs = [r for r in ledger() if r["model"] == "dr"][n_dr:]
        other = [r for r in ledger() if r["model"] == "m2"][n_m2:]
        check("a request running when Slurm stops the job is finished in one go (200), not cut and sent again",
              out["d"][0] == 200 and out["d2"][0] == 200 and [r["status"] for r in recs] == ["ok", "ok"],
              f"{str(out['d'])[:120]} {[r['status'] for r in recs]}")
        check("... and each request on it is booked until Slurm stopped the job, and no longer (Slurm counts a job's usage to"
              " its end time, not while it completes): two sharing about 0.5 s of their 8; another job's request in full (6 s)",
              len(recs) == 2 and all(r["billed"] is not None and 0.05 < r["billed"] < 3 for r in recs)
              and len(other) == 1 and other[0]["billed"] is not None and other[0]["billed"] > 4,
              f"{[r.get('billed') for r in recs]} other={[r.get('billed') for r in other]}")
        wait_ok("dq", limit=25)  # the same with the job script's other spelling: --shutdown-timeout=20
        open(os.path.join(W, "slurm", "killwait"), "w").write("10")
        n_dq = len([r for r in ledger() if r["model"] == "dq"])
        t = threading.Thread(target=lambda: out.update(q=req("dq")))
        t.start()
        time.sleep(0.5)
        fs("preempt", (job_of("dq") or [""])[0])
        t.join()
        os.remove(os.path.join(W, "slurm", "killwait"))
        recs = [r for r in ledger() if r["model"] == "dq"][n_dq:]
        check("... also when the job script writes --shutdown-timeout=20",
              out["q"][0] == 200 and [r["status"] for r in recs] == ["ok"], f"{str(out['q'])[:120]} {[r['status'] for r in recs]}")
        # Slurm ends the job (it is not requeued; PreemptMode CANCEL ends one too, marked PREEMPTED) while the model loads:
        # that is not a broken model, so the waiting request gets a new job at once, and an answer
        n0 = int(fs("count"))
        t = threading.Thread(target=lambda: out.update(c=req("cx")))
        t.start()
        t0 = time.time()
        while (job_of("cx") or ["", ""])[1] != "RUNNING" and time.time() - t0 < 15:
            time.sleep(0.2)
        time.sleep(1)
        fs("preempt", (job_of("cx") or [""])[0])
        t.join()
        code, _, b = wait_ok("cx", limit=30)
        check("stopped by Slurm while loading: never 'failed'; one new job, and the waiting request is answered",
              out["c"][0] == 200 and code == 200 and int(fs("count")) == n0 + 2,
              f"{out['c'][0]} {out['c'][2][:120]} then {code} sbatch+{int(fs('count')) - n0} {b[:120]}")
        # preempted before its worker runs (the site's set-up before it: a module, a container): no worker tells the
        # gateway, but Slurm's record of the job says PREEMPTED, so it is no broken model either
        n0 = int(fs("count"))
        t = threading.Thread(target=lambda: out.update(p=req("ps")))
        t.start()
        t0 = time.time()
        while (job_of("ps") or ["", ""])[1] != "RUNNING" and time.time() - t0 < 15:
            time.sleep(0.2)
        time.sleep(1)  # in its set-up (4 s)
        fs("preempt", (job_of("ps") or [""])[0])
        t.join()
        check("preempted before its worker runs: not taken for a broken model (Slurm's record says PREEMPTED); a new job, and the"
              " waiting request is answered", out["p"][0] == 200 and int(fs("count")) == n0 + 2,
              f"{out['p'][0]} {out['p'][2][:160]} sbatch+{int(fs('count')) - n0}")
        # a request is charged at the billing Slurm gives the shared job (2 a second for `bl`), not at a guessed rate
        wait_ok("bl", limit=25, key="k-bob")
        code, _, _ = req("bl", key="k-bob")
        last = ledger()[-1]
        check("charged at the shared job's billing from Slurm (2 x the busy time)", code == 200 and 0.8 <= last["billed"] <= 1.3, str(last))
        code, _, _ = req("bl", key="k-ivy")
        last = ledger()[-1]
        check("of a user's QoS, the lowest counts (ivy: normal 1, cheap 0.5 -> 2 x 0.5)", code == 200 and 0.4 <= last["billed"] <= 0.7, str(last))
        # the use of someone whose lowest QoS there counts half (UsageFactor 0.5) is charged as such a job: 2 x 0.5
        code, _, _ = req("bl", key="k-erin")
        last = ledger()[-1]
        check("charged as the user's lowest QoS counts it (billing 2 x UsageFactor 0.5)", code == 200 and 0.4 <= last["billed"] <= 0.7, str(last))
        json.dump({"yawn-bl": 4}, open(os.path.join(W, "slurm", "billing.json"), "w"))  # the next job costs 4 a second
        fs("preempt", (job_of("bl") or [""])[0])
        time.sleep(1)
        wait_ok("bl", limit=30, key="k-bob")
        code, _, _ = req("bl", key="k-bob")
        last = ledger()[-1]
        json.dump({"yawn-bl": 2}, open(os.path.join(W, "slurm", "billing.json"), "w"))
        check("the billing is read again for the next job, after a preemption (now 4: 4 x the busy time)",
              code == 200 and 1.6 <= last["billed"] <= 2.6, str(last))
        # a QoS the partition does not allow, or an association whose limits forbid GPUs: not served
        code, _, b = req("m1", key="k-fred")
        code2, _, b2 = req("m1", key="k-gina")
        check("no QoS the partition allows, or GPUs forbidden by the association's limits: 403", code == 403 and code2 == 403, f"{code} {code2}")
        # someone whose account the partition does not let in is not served
        code, _, b = req("m1", key="k-dave")
        check("an account the partition does not let in: 403", code == 403 and "no_slurm_account" in b, f"{code} {b[:160]}")
        check("usage decays with Slurm's half-life, read from Slurm (28 days here)", "half-life: 28 days" in gwlog(), gwlog()[:300])
        # requests held while the model starts count against the per-user limit (8 here)
        got = []
        ts = [threading.Thread(target=lambda: got.append(req("hc")[0])) for _ in range(10)]
        for th in ts:
            th.start()
        for th in ts:
            th.join()
        check("more requests held while the model starts than the per-user limit: the rest get 429", got.count(429) >= 2 and 200 in got, str(sorted(got)))
        # the order between users: Slurm's fair-share (bob 0.9 is ahead of alice 0.1; the settled service use comes with
        # the settling role's facts, tested in process)
        open(os.path.join(W, "slurm", "sshare"), "w").write("hpc|alice|0.1\nhpc|bob|0.9\nhpc|erin|0.5\n")
        time.sleep(13)  # read every 12 polls
        wait_ok("s1", key="k-erin")
        order = []
        def ask(key, who):
            req("s1", key=key)
            order.append(who)
        ts = [threading.Thread(target=ask, args=("k-erin", "erin"))]  # s1 has one slot: erin holds it, the others wait
        for th in ts:
            th.start()
        time.sleep(0.4)
        tb = [threading.Thread(target=ask, args=(k, w)) for k, w in (("k-alice", "alice"), ("k-bob", "bob"))]
        for th in tb:
            th.start()
            time.sleep(0.2)
        for th in ts + tb:
            th.join()
        check("order: Slurm's fair-share (bob 0.9 goes before alice 0.1)", order.index("bob") < order.index("alice"), str(order))
        # an account taken away stops within a few polls (whether a user may use it is asked again)
        slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"].replace("hpc|bob|normal,low|\n", ""))
        t0 = time.time()
        while req("m1", key="k-bob")[0] != 403 and time.time() - t0 < 30:
            time.sleep(1)
        took = time.time() - t0
        slurm_settings()
        check("an association taken away: the user is refused within a few polls", took < 30, f"{took:.0f}s")
        slurm_settings(**{"partition.gpu": GOOD["partition.gpu"].replace("AllowGroups=ALL", "AllowGroups=nosuchgroup")})
        t0 = time.time()
        while req("m1", key="k-bob")[0] != 403 and time.time() - t0 < 30:
            time.sleep(1)
        slurm_settings()
        check("a partition that lets in only a group the user is not in: 403 within a few polls", time.time() - t0 < 30, f"{time.time() - t0:.0f}s")
        time.sleep(13)  # let bob be let in again before the next test
        # a user who could not run their own job in the partition (no association) is not served, key or not
        code, _, b = req("m1", key="k-carol")
        check("no association: a key alone gets 403 no_slurm_account", code == 403 and "no_slurm_account" in b, f"{code} {b[:160]}")
        got = []
        ts = [threading.Thread(target=lambda: got.append(req("q")[0])) for _ in range(5)]  # 2 run, 3 wait for a slot
        [t.start() for t in ts]
        time.sleep(0.4)
        fs("preempt", (job_of("q") or [""])[0])
        [t.join() for t in ts]
        check("the job is preempted while requests wait for a slot: every one of them gets an answer", 0 not in got and len(got) == 5, str(got))

        # ---- busy cluster: the caller's own job serves them behind the same entry ----
        fs("busy", "on")
        code, _, b = req("o", key=k1)
        check("busy: 503 names the way out (llm-up)", code == 503 and "llm-up o" in b, b[:200])
        osb = json.load(open(os.path.join(W, "config.json")))["models"]["o"]["sbatch"]
        osb = osb if os.path.isabs(osb) else os.path.join(W, osb)
        mode0 = os.stat(osb).st_mode
        os.chmod(osb, mode0 | 0o002)
        try:
            outw = tool("llm-up", "o", "--time", "1:00:00")
        finally:
            os.chmod(osb, mode0)
        check("llm-up: a job script others may change is not run as the user (the gateway's account must not be able to make it"
              " run its code as them)", "may be changed by others" in outw and not job_of("o", "yawn-own-"), outw[-300:])
        out0 = tool("llm-up", "o")
        check("llm-up: refuses without a length (the user names how long the model is theirs)",
              "--time" in out0 and job_of("o", "yawn-own-") is None, out0)
        out1, out2 = tool("llm-up", "o", "--time", "1:00:00", "--qos", "low"), tool("llm-up", "o", "--time", "1:00:00")
        check("llm-up: submits the user's own job once", "submitted job" in out1 and "already have" in out2, out1 + out2)
        check("llm-up --qos: the job is submitted in that QoS", fs("squeue", "-h", "-n", "yawn-own-o", "-o", "%q") == "low",
              fs("squeue", "-h", "-n", "yawn-own-o", "-o", "%q"))
        code, _, b = wait_ok("o", key=k1, limit=25)
        last = ledger()[-1]
        check("own job: the user's request is answered by it, and nothing is booked by the gateway",
              code == 200 and last["backend"] == "own" and last["billed"] is None and last["user"] == ME, f"{code} {last}")
        check("own job: no cache salt is added (it serves one person)", code == 200 and json.loads(b).get("seen_cache_salt") is None, b[:200])
        check("own job: it serves only its owner", req("o")[0] == 503)
        op = worker_port(f"own job: {ME} serves o from job \\d+")
        check("own job: its worker refuses a direct call too", op and req("o", key=k1, port=op, path="/invocations")[0] == 401, str(op))
        oj = (job_of("o", "yawn-own-") or [""])[0]
        paused = [int(d) for d in os.listdir("/proc") if d.isdigit() and worker_of(d, oj)]
        for pid in paused:  # its worker stops beating (as when its heartbeats are refused, or the node is cut off)
            os.kill(pid, signal.SIGSTOP)
        time.sleep(6)  # beat_ttl_s (5 s) and a little
        n_led = len(ledger())
        code_l, _, b_l = req("o", key=k1)
        late_rec = ledger()[n_led:]
        for pid in paused:
            try:
                os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                paused = []  # (it is gone: the check below fails)
        code_b, _, _ = wait_ok("o", key=k1, limit=25)
        sock = uds_of(oj)
        n_led, n_gone = len(ledger()), gwlog().count(f"own job gone: root o job {oj}")
        if sock:
            os.rename(sock, sock + ".away")  # its server cannot be reached: the next request to the job fails on the way
        code_i, _, b_i = req("o", key=k1)
        failed_rec, gone_i = ledger()[n_led:], gwlog().count(f"own job gone: root o job {oj}") - n_gone
        if sock:
            os.rename(sock + ".away", sock)
        code_ib, _, _ = wait_ok("o", key=k1, limit=25)
        check("own job: a request to it that fails on the way is not sent to the shared model instead (they pay for their own job"
              " already): a 503 at once, its registration kept (not waiting for the worker to register again: a dead one never"
              " would); once its worker says it answers again, it serves them",
              sock and code_i == 503 and "own_job_not_answering" in b_i and not [r for r in failed_rec if r.get("backend") == "shared"]
              and gone_i == 0 and code_ib == 200 and ledger()[-1]["backend"] == "own",
              f"{sock} {code_i} {b_i[:160]} {failed_rec} {gone_i} {code_ib}")
        check("own job: while its worker does not answer, its user's requests are not sent to the shared model (they pay for their"
              " own job already): a 503 that names it and how to stop it; once it answers again, it serves them",
              paused and code_l == 503 and "own_job_not_answering" in b_l and "llm-up o --stop" in b_l
              and [r["status"] for r in late_rec] == ["own_not_answering"] and code_b == 200 and ledger()[-1]["backend"] == "own",
              f"{paused} {code_l} {b_l[:160]} {late_rec} {code_b}")
        fs("busy", "off")
        wait_ok("o", limit=25)  # alice: shared is back
        code, _, b = req("o", key=k1)
        check("shared back: the user's requests still go to their own job while it runs (theirs, already paid for)",
              code == 200 and ledger()[-1]["backend"] == "own", str(ledger()[-1]))
        outs = [open(os.path.join(W, "slurm", f"out.{j}")).read() for j in (job_of("o")[0], job_of("o", "yawn-own-")[0])]
        check("the shared and the own job's workers beat every quarter of the gateway's beat_ttl_s (5 s here)",
              all("heartbeat every 1.25 s" in t for t in outs), " | ".join(t[:160] for t in outs))
        time.sleep(5)
        check("own job: it is not stopped for being idle or because shared is back (it ends at its time, or when its owner stops it)",
              job_of("o", "yawn-own-") is not None, str(job_of("o", "yawn-own-")))
        tool("llm-up", "o", "--stop")
        t0 = time.time()
        while job_of("o", "yawn-own-") is not None and time.time() - t0 < 15:
            time.sleep(0.3)
        code, _, b = wait_ok("o", key=k1, limit=25)
        check("after llm-up --stop: the user's requests go to the shared model again, and are booked there",
              code == 200 and ledger()[-1]["backend"] == "shared" and ledger()[-1]["billed"] is not None, str(ledger()[-1]))
        open(os.path.join(W, "slurm", "gpus"), "w").write("1 yawn-sx")  # no extra job of sx starts: it would race the own job
        wait_ok("sx", key="k-bob", limit=25)  # one slot; a request takes 8 s
        tb = threading.Thread(target=lambda: req("sx", key="k-bob"))
        tb.start()
        time.sleep(0.5)
        mine = {}
        tm = threading.Thread(target=lambda: mine.update(r=req("sx", key=k1)))  # waits for the slot behind bob's
        tm.start()
        tool("llm-up", "sx", "--time", "1:00:00")  # meanwhile the user's own job becomes ready
        tm.join()
        tb.join()
        last = [r for r in ledger() if r["model"] == "sx" and r["user"] == ME][-1:]
        check("a user's own job that becomes ready while their request waits for a slot takes the request (not booked on the"
              " shared model)", mine["r"][0] == 200 and last and last[0]["backend"] == "own" and last[0]["billed"] is None,
              f"{mine['r'][0]} {last}")
        tool("llm-up", "sx", "--stop")
        t0 = time.time()
        while job_of("sx", "yawn-own-") is not None and time.time() - t0 < 15:
            time.sleep(0.3)

        os.remove(os.path.join(W, "slurm", "gpus"))

        # ---- replicas: while requests wait for a slot, the gateway asks Slurm for as many more jobs as they need ----
        bills = json.load(open(os.path.join(W, "slurm", "billing.json")))
        json.dump(dict(bills, **{"yawn-sx+2": 2}), open(os.path.join(W, "slurm", "billing.json"), "w"))  # sx+2 costs 2 a second
        wait_ok("sx", key="k-bob", limit=25)  # one slot; a request takes 8 s

        def burst(n):  # n requests to sx at once (bob and alice in turn)
            out = []
            ts = [threading.Thread(target=lambda k=k: out.append(req("sx", key=k)[0])) for k in (["k-bob", "k-alice"] * n)[:n]]
            for t in ts:
                t.start()
                time.sleep(0.2)
            return ts, out
        n0 = gwlog().count("sx: submitted job")
        ts, out = burst(4)  # one slot: three wait, and three more jobs are asked for at once
        time.sleep(3)
        asked = gwlog().count("sx: submitted job") - n0
        [t.join() for t in ts]
        recs = [r for r in ledger() if r["model"] == "sx" and r.get("billed") is not None][-4:]
        x2, first = (job_of("sx+2") or [""])[0], (job_of("sx") or [""])[0]
        on_x2, on_first = [r["billed"] for r in recs if r["job"] == x2], [r["billed"] for r in recs if r["job"] == first]
        json.dump(bills, open(os.path.join(W, "slurm", "billing.json"), "w"))
        check("requests that wait for a slot get as many more jobs of the model as they need, asked at once (3 for 3); each job's"
              " busy time is booked in full, at its own rate (sx+2 costs 2 a second)", asked == 3 and out.count(200) == 4
              and len({r["job"] for r in recs}) == 4 and on_x2 and on_x2[0] > 14.4 and on_first and 7.2 < on_first[0] < 8.8,
              f"asked={asked} {out} {[(r['job'], r['billed']) for r in recs]} sx+2={x2} sx={first}")
        open(os.path.join(W, "slurm", "gpus"), "w").write("4 yawn-sx")  # sx and its three extra jobs run; no further one starts
        ts, out = burst(5)  # four slots: the fifth waits, and sx+5 is asked for
        t0 = time.time()
        while job_of("sx+5") is None and time.time() - t0 < 10:
            time.sleep(0.3)
        pending = job_of("sx+5")
        [t.join() for t in ts]
        t0 = time.time()
        while job_of("sx+5") is not None and time.time() - t0 < 10:
            time.sleep(0.3)
        os.remove(os.path.join(W, "slurm", "gpus"))
        check("an extra job that does not run yet is cancelled once no request waits for a slot; the model's first job stays",
              pending and pending[1] == "PENDING" and job_of("sx+5") is None and job_of("sx") is not None
              and "no request waits for a slot any more" in gwlog(), f"pending={pending} now={job_of('sx+5')} first={job_of('sx')}")
        fs("scancel", (job_of("sx") or [""])[0])  # the model's first job ends (as Slurm may end it); its extra jobs serve
        t0 = time.time()
        while job_of("sx") is not None and time.time() - t0 < 10:
            time.sleep(0.3)
        time.sleep(1.5)  # the gateway sees it gone (its slots are the three extra jobs')
        n1 = gwlog().count("sx: submitted job")
        ts, out = burst(4)  # three slots: one request waits, and one more job is asked for though the first job is gone
        [t.join() for t in ts]
        check("with the model's first job gone, a request that waits for a slot still gets one more job asked for",
              out.count(200) == 4 and gwlog().count("sx: submitted job") - n1 == 1, f"{out} +{gwlog().count('sx: submitted job') - n1}")
        for line in fs("squeue", "-h", "-o", "%i|%j").splitlines():
            if line.split("|")[1].startswith("yawn-sx"):
                fs("scancel", line.split("|")[0])

        # ---- registration: only with a token the gateway knows, only over TCP ----
        wait_ok("m1")  # (while others held every GPU, the idle shared jobs were let go to the waiting ones)
        jt = json.loads(subprocess.run([sys.executable, "-c", "from yawn_slurm import common; import json; print(json.dumps(common.info()))"],
                                       env=ENV, capture_output=True, text=True).stdout)["job_token"]
        r0 = raw(GWPORT, post_raw("/gw/register", {"model": "o", "job": job_of("m1")[0], "port": 9, "secret": "x"}, key=k1))
        check("registration with a user's key: refused (401; own jobs prove themselves with the job token)", b" 401 " in r0.split(b"\r\n")[0], r0[:200])
        r0 = raw(GWPORT, post_raw("/gw/register", {"model": "o", "job": job_of("m1")[0], "port": 9, "secret": "x"}, key=jt))
        check("registration with the user's job token for a job that is not their own job: refused (503: it is not among the users'"
              " own jobs read from Slurm; the worker of a real own job tries again)", b" 503 " in r0.split(b"\r\n")[0], r0[:200])
        r = subprocess.run(FS + ["sbatch", "--parsable", "-J", "yawn-own-o", os.path.join(W, "bin", "sleep.sh")],
                           env={**ENV, "FAKESLURM_USER": "mallory"}, capture_output=True, text=True)
        mj = r.stdout.strip()
        t0 = time.time()
        while fs("squeue", "-h", "-n", "yawn-own-o", "-o", "%T").find("RUNNING") < 0 and time.time() - t0 < 10:
            time.sleep(0.3)
        time.sleep(2.5)  # the users' own jobs are read at every poll
        r0 = raw(GWPORT, post_raw("/gw/register", {"model": "o", "job": mj, "port": 9, "secret": "x"}, key=jt))
        check("registration with the user's job token for someone else's job of the right name: refused (403)",
              b" 403 " in r0.split(b"\r\n")[0], r0[:200])
        fs("scancel", mj)
        reg = {"model": "m1", "job": "1", "port": 9, "secret": "x"}
        r1 = raw(GWPORT, post_raw("/gw/register", reg, key="nobody"))
        r2 = raw(GWPORT, post_raw("/gw/register", {**reg, "port": "x"}))
        check("register: unknown token 401, bad port 400", b" 401 " in r1[:20] and b" 400 " in r2[:20], (r1[:30] + r2[:30]).decode(errors="replace"))
        mk = (fs("squeue", "-h", "-n", "yawn-m1", "-t", "RUNNING", "-o", "%i|%k").split() or ["|"])[0].split("|")
        import hashlib
        import hmac
        sec = bytes.fromhex(open(os.path.join(W, "job.secret")).read().strip())
        before_marks = "shared-" + hmac.new(sec, b"shared\0m1", hashlib.sha256).hexdigest()[:40]
        other_mark = "shared-" + hmac.new(sec, b"shared\0m1\0" + b"0" * 16, hashlib.sha256).hexdigest()[:40]
        r3 = raw(GWPORT, post_raw("/gw/register", {"model": "m1", "job": mk[0], "port": 9, "secret": "x"}, key=before_marks))
        r4 = raw(GWPORT, post_raw("/gw/register", {"model": "m1", "job": mk[0], "port": 9, "secret": "x"}, key=other_mark))
        check("a shared job is submitted with a mark of its own (--comment), and a token made for another mark, or the model's from"
              " before marks, does not register in its place (401): a token seen on the network serves no other job",
              re.fullmatch(r"[0-9a-f]{16}", mk[1]) is not None and b" 401 " in r3[:20] and b" 401 " in r4[:20],
              f"{mk} {r3[:30]} {r4[:30]}")
        def info_():
            return json.loads(subprocess.run([sys.executable, "-c", "from yawn_slurm import common; import json; print(json.dumps(common.info()))"],
                                             env=ENV, capture_output=True, text=True).stdout)
        i1, i2 = info_(), info_()  # (llm-up asks once for each job it submits)
        oj = fs("sbatch", "--parsable", "-J", "yawn-own-o", "--comment", i1["job_mark"], os.path.join(W, "bin", "sleep.sh"))
        t0 = time.time()
        while fs("squeue", "-h", "-j", oj, "-o", "%T") != "RUNNING" and time.time() - t0 < 10:
            time.sleep(0.3)
        time.sleep(2.5)  # the users' own jobs are read at every poll
        reg_o = {"model": "o", "job": oj, "port": 9, "secret": "x"}
        r_other = raw(GWPORT, post_raw("/gw/register", reg_o, key=i2["job_token"]))  # a token made for another job
        r_mine = raw(GWPORT, post_raw("/gw/register", reg_o, key=i1["job_token"]))  # the one made for this job
        r_other2 = raw(GWPORT, post_raw("/gw/register", dict(reg_o, port=10), key=i2["job_token"]))  # and once it registered
        gone0 = gwlog().count(f"own job gone: {ME} o job {oj}")
        raw(GWPORT, post_raw("/gw/unregister", {"model": "o", "job": oj}, key=i2["job_token"]))
        time.sleep(0.3)
        gone1 = gwlog().count(f"own job gone: {ME} o job {oj}")
        raw(GWPORT, post_raw("/gw/unregister", {"model": "o", "job": oj}, key=i1["job_token"]))
        time.sleep(0.3)
        gone2 = gwlog().count(f"own job gone: {ME} o job {oj}")
        old_tok = "job-" + ME + "-" + hmac.new(sec, ME.encode(), hashlib.sha256).hexdigest()[:40]  # (as before marks)
        r_old_c = raw(GWPORT, post_raw("/gw/register", reg_o, key=old_tok))  # (a job with a comment: not one from before marks)
        fs("scancel", oj)
        t0 = time.time()
        while fs("squeue", "-h", "-j", oj, "-o", "%T") == "RUNNING" and time.time() - t0 < 15:
            time.sleep(0.3)
        oj2 = fs("sbatch", "--parsable", "-J", "yawn-own-o", os.path.join(W, "bin", "sleep.sh"))  # (as an earlier llm-up: no comment)
        t0 = time.time()
        while fs("squeue", "-h", "-j", oj2, "-o", "%T") != "RUNNING" and time.time() - t0 < 10:
            time.sleep(0.3)
        time.sleep(2.5)  # the users' own jobs are read at every poll
        r_old = raw(GWPORT, post_raw("/gw/register", dict(reg_o, job=oj2), key=old_tok))
        code_old, h_old, b_old = req("o", key=k1)
        fs("scancel", oj2)
        check("a user's own job registers only with the token made for it (llm-up asks for one for each job, with a mark it gives"
              " the job as its --comment, which the gateway reads in Slurm): another job's token of the same user is refused (403),"
              " also once the job registered, and does not unregister it; one of the form before marks (one a user, for all their"
              " jobs) is refused too, and only for a job with no comment (as from an earlier llm-up) are their requests told to"
              " stop the job and start it again (503, not tried again)",
              i1["job_mark"] != i2["job_mark"] and re.fullmatch(r"[0-9a-f]{16}", i1["job_mark"]) is not None
              and b" 403 " in r_other[:20] and b" 200 " in r_mine[:20] and b" 403 " in r_other2[:20] and gone1 == gone0
              and gone2 == gone0 + 1 and b" 403 " in r_old_c[:20] and b"earlier llm-up" not in r_old_c
              and b" 403 " in r_old[:20] and b"earlier llm-up" in r_old
              and code_old == 503 and "own_job_not_answering" in b_old and "earlier llm-up" in b_old
              and {k.lower(): v for k, v in h_old.items()}.get("x-should-retry") == "false",
              f"{r_other[:40]} {r_mine[:40]} {r_other2[:40]} gone {gone0} {gone1} {gone2} {r_old_c[:120]} {r_old[:200]} {code_old}"
              f" {b_old[:200]}")
        t0 = time.time()
        while fs("squeue", "-h", "-j", oj2, "-o", "%T") == "RUNNING" and time.time() - t0 < 15:
            time.sleep(0.3)
        time.sleep(2.5)  # (the facts read again: no own job of the model for this user)
        n_sb = int(fs("count"))
        for forged in (other_mark, before_marks, "job-alice-" + "0" * 40):
            raw(GWPORT, post_raw("/gw/unregister", {"model": "m1", "job": mk[0], "why": "stopped by Slurm"}, key=forged))
        code5 = req("m1")[0]
        check("an unregister with a token that is not the job's own changes nothing: the job goes on serving, no new one is submitted",
              code5 == 200 and int(fs("count")) == n_sb, f"{code5} {n_sb} {fs('count')}")
        odd = [raw(GWPORT, post_raw("/gw/register", {"model": "m1", "job": mk[0], "port": 9, "secret": "x"}, key=k))
               for k in ("shared-\u00e9" + "0" * 39, "job-alice-\u00e9" + "0" * 39)]
        check("a token with other than ASCII in it is refused like any wrong one (401), not a 500", all(b" 401 " in r[:20] for r in odd),
              " ".join(r[:30].decode(errors="replace") for r in odd))
        big = raw(GWPORT, f"POST /gw/register HTTP/1.0\r\nAuthorization: Bearer {jt}\r\nContent-Length: 5000\r\n\r\n".encode())
        bare = raw(GWPORT, b"POST /gw/register HTTP/1.0\r\nContent-Length: 3000\r\n\r\n")
        check("the workers' paths take a few kilobytes at most (413), and nothing without a token (401), before the body is read",
              b" 413 " in big[:20] and b" 401 " in bare[:20], (big[:30] + bare[:30]).decode(errors="replace"))

        # ---- bodies, paths, connections ----
        out = raw(GWPORT, post_raw("/v1/chat/completions", b"[1, 2]"))
        check("a JSON body that is not an object -> 400", b" 400 " in out[:20], out[:200])
        out = raw(GWPORT, post_raw("/metrics", {"model": "m1"}))
        out2 = raw(GWPORT, post_raw("/invocations", {"model": "m1"}))
        check("paths: anything but the model API -> 404, nothing sent on", b" 404 " in out[:20] and b" 404 " in out2[:20], (out[:60] + out2[:60]).decode(errors="replace"))
        ep = start_gateway("edge.json", "edge.log", cwd=place("edge"))
        time.sleep(1.5)
        try:
            out = raw(EDGEPORT, f"POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer k-alice\r\nContent-Length: {2 * 2**20}\r\n\r\n".encode())
            check("a body over max_body_mb -> 413 without reading it", b" 413 " in out[:20], out[:200])
            idle = [socket.create_connection(("127.0.0.1", EDGEPORT)) for _ in range(2)]
            for _ in range(15):  # (once the gateway has taken both in: under load that can take longer than a moment)
                time.sleep(0.1)
                out = raw(EDGEPORT, b"GET /v1/models HTTP/1.0\r\nAuthorization: Bearer k-alice\r\n\r\n")
                if b" 503 " in out[:20]:
                    break
            check("connection cap: the next connection gets a quick 503, not a thread", b" 503 " in out[:20] and b"too_many" in out, out[:120])
            time.sleep(2.5)
            out = raw(EDGEPORT, b"GET /v1/models HTTP/1.0\r\nAuthorization: Bearer k-alice\r\n\r\n")
            check("silent connections are dropped after client_timeout_s, and service goes on", b" 200 " in out[:20], out[:120])
            [c.close() for c in idle]
            wait_ok("slow", port=EDGEPORT, stream=True)  # streams send bytes all along, so they pass the 1 s limit
            n0 = len(ledger(os.path.join("edge", "ledger.jsonl")))
            t0 = time.time()
            code, h_t, b = req("slow", port=EDGEPORT)  # a 4 s answer in one piece
            dt = time.time() - t0
            sent = [r for r in ledger(os.path.join("edge", "ledger.jsonl"))[n0:] if r.get("backend")]
            check("a model slower than backend_timeout_s: one 504, the request is not sent again, and the reply says"
                  " x-should-retry: false (nor would a client's SDK send it again)",
                  code == 504 and dt < 3 and len(sent) == 1 and sent[0]["status"] == "backend_timeout"
                  and {k.lower(): v for k, v in h_t.items()}.get("x-should-retry") == "false", f"{code} {dt:.1f}s {sent} {h_t}")
        finally:
            ep.terminate()

        # ---- a server's places: what it says, the order in it, what is paid, a client that leaves ----
        SQ = BASE + 11
        json.dump({"listen": f"127.0.0.1:{SQ}", "key_socket": os.path.join(W, "sq-key.sock"), "poll_s": 1, "hold_s": 3,
                   "hold_loading_s": 30, "max_waiting_per_user": 16,
                   "models": {"uu": {"sbatch": NOSEQ}, "kk": {"sbatch": SEQ2}, "kv": {"sbatch": KV2}, "cg": {"sbatch": SB}}, "facts": RUN_FACTS},
                  open(os.path.join(W, "sq.json"), "w"))
        sqd = place("sq")
        sq = start_gateway("sq.json", "sq.log", cwd=sqd)
        time.sleep(1.5)

        def sqlog():
            return open(os.path.join(W, "sq.log")).read()

        def events(tag=None):
            try:
                ev = [json.loads(ln) for ln in open(os.path.join(W, "vllm_events.log"))]
            except OSError:
                return []
            return [e for e in ev if tag is None or e.get("tag") == tag]
        try:
            t0 = time.time()
            code, h_u, b = req("uu", port=SQ)
            dt = time.time() - t0
            code2, _, b2 = req("uu", port=SQ)
            subs = sqlog().count("uu: submitted job")
            open(NOSEQ, "a").write("# changed\n")  # (still without the number: it is tried once more, as it changed)
            code3, _, _ = req("uu", port=SQ)
            subs3 = sqlog().count("uu: submitted job")
            check("a job script whose server does not say how many requests it runs at once: the worker says so before it starts"
                  " the server and ends; the request is told why within seconds (model_unusable), and no job of it is submitted"
                  " again until the script changes",
                  code == 503 and "model_unusable" in b and "--max-num-seqs" in b and dt < 15 and code2 == 503 and "model_unusable" in b2
                  and subs == 1 and code3 == 503 and subs3 == 2 and {k.lower(): v for k, v in h_u.items()}.get("x-should-retry") == "false",
                  f"{code} {dt:.1f}s {b[:200]} {code2} subs={subs} {code3} subs3={subs3} {h_u}")

            code, _, b = wait_ok("kk", port=SQ, limit=40, extra={"priority": -5}, )
            body = json.loads(b) if code == 200 else {}
            hdr = urllib.request.Request(f"http://127.0.0.1:{SQ}/v1/embeddings", data=json.dumps(
                {"model": "kk", "input": ["a", "b"], "priority": -7}).encode(), headers={
                "Authorization": "Bearer k-alice", "Content-Type": "application/json", "x-VLLM-priority": "-9", "X-Vllm-Priority": "-8"})
            try:
                with urllib.request.urlopen(hdr, timeout=60) as r:
                    emb = json.loads(r.read())
            except Exception as e:  # noqa: BLE001
                emb = {"error": str(e)}
            check("the gateway gives each request to a shared server its place in the server's order (a negative number from"
                  " Slurm's order): the client's own priority, in the body or in X-Vllm-Priority (any case, twice), never reaches it",
                  code == 200 and isinstance(body.get("seen_priority"), int) and body["seen_priority"] < -2 ** 61
                  and body.get("seen_priority_header") is None and isinstance(emb.get("seen_priority"), int)
                  and emb["seen_priority"] < -2 ** 61, f"{code} {body.get('seen_priority')} {body.get('seen_priority_header')} {emb}")
            bad_ = {"n as text": ("/v1/chat/completions", {"n": "8"}), "n as a float": ("/v1/chat/completions", {"n": 8.0}),
                    "n as true": ("/v1/chat/completions", {"n": True}), "stream as text": ("/v1/chat/completions", {"stream": "false"}),
                    "stream as 0": ("/v1/chat/completions", {"stream": 0}), "prompt of floats": ("/v1/completions", {"prompt": [1.5]}),
                    "input as an object": ("/v1/embeddings", {"input": {"a": 1}})}
            said_ = {}
            for tag_, (p_, x_) in bad_.items():
                c_, _, b_ = req("kk", port=SQ, path=p_, extra=x_)
                said_[tag_] = (c_, (json.loads(b_).get("error") or {}).get("code") if b_.startswith("{") else b_[:60],
                               next((f for f in ("`n`", "`stream`", "`prompt`", "`input`") if f in b_), None))
            check("a field the server would read as another value than the gateway counts is refused (400 invalid_request, naming"
                  " it): n as \"8\", 8.0 or true (vLLM runs 8 or 1), stream as \"false\" or 0 (vLLM reads false), a prompt or an"
                  " input of another shape", all(v[:2] == (400, "invalid_request") and v[2] for v in said_.values()), str(said_))
            good_ = [req("kk", port=SQ, path=p_, extra=x_)[0] for p_, x_ in (("/v1/chat/completions", {"n": 2}),
                     ("/v1/completions", {"prompt": [[1, 2], [3]]}), ("/v1/embeddings", {"input": [[1, 2], [3]]}))]
            n_e = len(ledger(os.path.join("sq", "ledger.jsonl")))
            c_e, _, b_e = req("kk", port=SQ, path="/v1/embeddings", extra={"input": "x", "stream": True})
            row_e = ledger(os.path.join("sq", "ledger.jsonl"))[n_e:]
            t_e = time.time()
            c_n = req("kk", port=SQ)[0]
            dt_e = time.time() - t_e
            conv = [{"role": "user", "content": "c"}]
            n_v = len(ledger(os.path.join("sq", "ledger.jsonl")))
            emb_ = [req("kk", port=SQ, path="/v1/embeddings", extra=x_)[0] for x_ in (
                {"messages": [conv, conv, conv]}, {"input": conv}, {"input": [conv, conv]}, {"messages": conv})]
            rows_v = [r.get("seats") for r in ledger(os.path.join("sq", "ledger.jsonl"))[n_v:] if r.get("path") == "/v1/embeddings"]
            both_ = req("kk", port=SQ, path="/v1/embeddings", extra={"input": "x", "messages": conv})
            empty_ = req("kk", port=SQ, path="/v1/embeddings", extra={"messages": []})
            check("an embedding request in the shapes vLLM 0.34 takes passes and is counted as it runs: conversations in messages or"
                  " in input are one sequence each (3, 1, 2, 1); input and messages together, or an empty conversation, is refused"
                  " (400: not known to be run as counted)",
                  emb_ == [200] * 4 and rows_v == [3, 1, 2, 1] and both_[0] == 400 and "not both" in both_[2]
                  and empty_[0] == 400 and "`messages`" in empty_[2], f"{emb_} {rows_v} {both_[:1]} {both_[2][:100]} {empty_[:1]}")
            check("the same fields in the types the gateway counts pass (n 2, prompt and input as lists of token ids); an embedding"
                  " request that asks for a stream gets the server's one answer, read as one (not as a stream cut short: the job"
                  " is not dropped, and the next request is answered at once)",
                  good_ == [200, 200, 200] and c_e == 200 and "model_interrupted" not in b_e and [r["status"] for r in row_e] == ["ok"]
                  and c_n == 200 and dt_e < 6, f"{good_} {c_e} {b_e[-120:]} {row_e} {c_n} {dt_e:.1f}s")

            # erin (QoS cheap, below alice's low: Slurm starts alice's job first) fills both places with requests of 4 answers
            got, lock_ = {}, threading.Lock()

            def ask(key, tag, n, stream=False):
                t = time.time()
                c, _, bb = req("kk", key=key, port=SQ, stream=stream, extra={"n": n, "messages": [{"role": "user", "content": tag}]})
                with lock_:
                    got[tag] = (c, time.time() - t)
            ts = [threading.Thread(target=ask, args=("k-erin", f"e{i}", 4)) for i in range(2)]
            for th in ts:
                th.start()
            time.sleep(1.0)  # both are in the server; most of their parts wait there
            ta = threading.Thread(target=ask, args=("k-alice", "a1", 1))
            ta.start()
            for th in ts + [ta]:
                th.join()
            ea, ee = events("a1"), [e for i in range(2) for e in events(f"e{i}")]
            a_start = min((e["t"] for e in ea if e["ev"] == "start"), default=None)
            later = [e for e in ee if e["ev"] == "start" and a_start and e["t"] > a_start]
            check("a request that takes several places is sent as one, and its parts start in the server as places free; a later"
                  " request of a user Slurm would start first goes beyond the server's number (it would start before what waits"
                  " there) and starts before the waiting parts, as Slurm starts the job of higher priority first",
                  got.get("a1", (0,))[0] == 200 and all(got.get(f"e{i}", (0,))[0] == 200 for i in range(2)) and a_start
                  and len(later) >= 4 and got["a1"][1] < 5, f"{got} later={len(later)}")
            rows = [r for r in ledger(os.path.join("sq", "ledger.jsonl")) if r.get("model") == "kk" and r.get("status") == "ok"]
            seats = sorted(r.get("seats") for r in rows[-3:])
            check("the request log says how many places each request took and when its first line came",
                  seats == [1, 4, 4] and all(isinstance(r.get("first_s"), (int, float)) for r in rows[-3:]), str(rows[-3:]))

            n_ev = len(events())
            s_ = socket.create_connection(("127.0.0.1", SQ))
            body_ = json.dumps({"model": "cg", "messages": [{"role": "user", "content": "gone1"}]}).encode()
            s_.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer k-alice\r\nContent-Type: application/json\r\n"
                       b"Content-Length: " + str(len(body_)).encode() + b"\r\n\r\n" + body_)
            t0 = time.time()
            while not events("gone1") and time.time() - t0 < 40:  # (the model loads first)
                time.sleep(0.2)
            time.sleep(0.5)
            s_.close()  # the client leaves while its request runs
            t1 = time.time()
            while not [e for e in events("gone1") if e["ev"] == "abort"] and time.time() - t1 < 5:
                time.sleep(0.1)
            cut_s = time.time() - t1
            time.sleep(0.5)
            row = [r for r in ledger(os.path.join("sq", "ledger.jsonl")) if r.get("model") == "cg"][-1:]
            t2 = time.time()
            code, _, _ = req("cg", port=SQ, extra={"messages": [{"role": "user", "content": "after"}]})
            again = time.time() - t2
            check("a client that leaves while its request runs in the server has it cut there within about a second (the server"
                  " stops it), booked as client_gone, not as the server's failure: the next request is answered at once",
                  cut_s < 2.5 and row and row[0]["status"] == "client_gone" and code == 200 and again < 12,
                  f"cut after {cut_s:.1f}s {row} {code} {again:.1f}s")
            s_ = socket.create_connection(("127.0.0.1", SQ))  # a stream read to its end, and the client goes at once
            body_ = json.dumps({"model": "kk", "stream": True, "messages": [{"role": "user", "content": "done1"}]}).encode()
            s_.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer k-alice\r\nContent-Type: application/json\r\n"
                       b"Content-Length: " + str(len(body_)).encode() + b"\r\n\r\n" + body_)
            buf = b""
            s_.settimeout(60)
            while b"[DONE]\n\n" not in buf:
                chunk = s_.recv(4096)
                if not chunk:
                    break
                buf += chunk
            s_.close()
            time.sleep(1.5)
            row = [r for r in ledger(os.path.join("sq", "ledger.jsonl")) if r.get("model") == "kk" and r.get("stream")][-1:]
            check("a client that reads a stream to its end ([DONE]) and closes at once is booked ok (all of it reached it)",
                  b"[DONE]" in buf and row and row[0]["status"] == "ok", f"{buf[-60:]} {row}")
            def pair(first, then, gap):  # two requests to kk, the second `gap` s after the first -> their ledger rows
                n0_ = len(ledger(os.path.join("sq", "ledger.jsonl")))
                ts_ = [threading.Thread(target=req, args=("kk",), kwargs={"key": first[0], "port": SQ, "stream": first[2], "extra": first[1]})]
                ts_[0].start()
                time.sleep(gap)
                ts_.append(threading.Thread(target=req, args=("kk",), kwargs={"key": then[0], "port": SQ, "stream": then[2], "extra": then[1]}))
                ts_[1].start()
                for th in ts_:
                    th.join()
                time.sleep(0.3)
                return {r["user"]: r for r in ledger(os.path.join("sq", "ledger.jsonl"))[n0_:] if r.get("model") == "kk"}
            rows = pair(("k-erin", {"messages": [{"role": "user", "content": "pe"}]}, False),
                        ("k-alice", {"n": 2, "messages": [{"role": "user", "content": "pa"}]}, False), 0.5)
            ev_ = {(e["tag"], e["child"], e["ev"]): e["t"] for e in events() if e.get("tag") in ("pe", "pa")}
            check("the copy of a server's places follows the server: erin's request that runs keeps its place when alice's later"
                  " request of 2 parts (a smaller number) comes; alice's second part starts when erin's ends. Paid by the places"
                  " each holds: erin 0.625 (0.5 s alone, 1.5 s half, at UsageFactor 0.5), alice 2.75",
                  ev_.get(("pa", 1, "start"), 0) - ev_.get(("pe", 0, "end"), 0) < 0.3 and abs(rows["erin"]["billed"] - 0.625) < 0.15
                  and abs(rows["alice"]["billed"] - 2.75) < 0.3, f"{[(u, r['billed'], r['s']) for u, r in rows.items()]} {ev_}")
            rows = pair(("k-alice", {"n": 2, "fake_steps": [5, 30], "messages": [{"role": "user", "content": "sa"}]}, True),
                        ("k-erin", {"messages": [{"role": "user", "content": "se"}]}, False), 0.2)
            ev_ = {(e["tag"], e["child"], e["ev"]): e["t"] for e in events() if e.get("tag") in ("sa", "se")}
            check("a streamed answer of several parts: each part's end is seen by its finish_reason, and its place goes to the"
                  " next waiting part in the copy, as in the server (erin's request starts when alice's short part ends, and"
                  " pays for its 2 s at half: 0.5; alice 2.0 for 3 s)",
                  abs(ev_.get(("se", 0, "start"), 0) - ev_.get(("sa", 0, "end"), 9)) < 0.3 and abs(rows["erin"]["billed"] - 0.5) < 0.15
                  and abs(rows["alice"]["billed"] - 2.0) < 0.25, f"{[(u, r['billed'], r['s']) for u, r in rows.items()]} {ev_}")
            wait_ok("kv", port=SQ, limit=40, extra={"messages": [{"role": "user", "content": "kvwarm"}]})
            n_kv = len([r for r in ledger(os.path.join("sq", "ledger.jsonl")) if r.get("model") == "kv"])
            ts = [threading.Thread(target=req, args=("kv",), kwargs={"port": SQ, "extra": {"messages": [{"role": "user", "content": f"kv{i}"}]}})
                  for i in range(4)]
            for th in ts:
                th.start()
                time.sleep(0.2)
            for th in ts:
                th.join()
            rows = [r for r in ledger(os.path.join("sq", "ledger.jsonl")) if r.get("model") == "kv"][n_kv:]
            starts = sorted(e["t"] for i in range(4) for e in events(f"kv{i}") if e["ev"] == "start")
            early, late = [r["billed"] for r in rows[:2]], [r["billed"] for r in rows[2:]]
            check("a limit (stated): where the server's memory holds fewer sequences than it says (2 of 4), the gateway sends 4,"
                  " and the two that wait in the server pay while they wait (about 0.5 s each of 2 s waited; the two that ran at"
                  " once pay 0.5 each for their 2 s)", len(rows) == 4 and len(starts) == 4 and starts[2] - starts[1] > 1.0
                  and sum(late) > 2 * sum(early), f"early={early} late={late} starts={[round(t_ - starts[0], 1) for t_ in starts]}")
        finally:
            sq.terminate()

        # ---- connections kept for the workers: clients cannot take them all ----
        CP = BASE + 12
        json.dump({"listen": f"127.0.0.1:{CP}", "key_socket": os.path.join(W, "cp-key.sock"), "poll_s": 1, "beat_ttl_s": 4,
                   "hold_s": 3, "hold_loading_s": 8, "max_connections": 16,
                   "models": {"cc": {"sbatch": SEQ1}, "ld": {"sbatch": SEQ1}}, "facts": RUN_FACTS}, open(os.path.join(W, "cp.json"), "w"))
        cp = start_gateway("cp.json", "cp.log", cwd=place("cp"))
        try:
            time.sleep(1.5)
            first = wait_ok("cc", port=CP, limit=40)[0]
            out_cc = os.path.join(W, "slurm", f"out.{(job_of('cc') or [''])[0]}")

            def beats_refused():  # what the job's worker says when a heartbeat is turned away
                try:
                    text_ = open(out_cc).read()
                    return text_.count("the gateway refused the registration") + text_.count("gateway not reachable")
                except OSError:
                    return -1
            refused0 = beats_refused()
            got, lk = [], threading.Lock()
            go = threading.Event()

            def ask_ld():
                go.wait()
                c_, _, b_ = req("ld", port=CP, timeout=90)
                with lk:
                    got.append((c_, (json.loads(b_).get("error") or {}).get("code") if c_ != 200 and b_.startswith("{") else None))
            ts = [threading.Thread(target=ask_ld) for _ in range(16)]  # held while ld's model loads (30 s): 3 s, then 8 s
            for th in ts:
                th.start()
            go.set()
            for th in ts:
                th.join()
            turned = beats_refused() - refused0
            code_cc = req("cc", port=CP, timeout=30)[0]
            kinds = sorted(k_ for c_, k_ in got if c_ == 503)
            check("clients' requests use all connections but those kept for the workers (2 of 16): with 16 held at once (for a"
                  " model that loads), two get a quick 503 too_many_connections; another job's heartbeats still pass for the"
                  " 11 s the rest hold theirs (beat_ttl_s 4: none turned away, at most one in the moment the two were), and it"
                  " still answers at once",
                  first == 200 and refused0 >= 0 and len(got) == 16 and kinds.count("too_many_connections") == 2
                  and kinds.count("model_loading") + kinds.count("model_starting") == 14 and turned <= 1 and code_cc == 200,
                  f"{first} {kinds} beats turned away: {turned} cc: {code_cc}")
        finally:
            cp.terminate()

        # ---- start-up checks ----
        def refused(cfg_change, word):
            c = {**json.load(open(os.path.join(W, "edge.json"))), "listen": f"127.0.0.1:{BASE + 6}", **cfg_change}
            json.dump(c, open(os.path.join(W, "bad.json"), "w"))
            try:
                r = subprocess.run([sys.executable, "-m", "yawn_slurm.gateway", os.path.join(W, "bad.json")], env=ENV, cwd=W,
                                   capture_output=True, text=True, timeout=10)
                return r.returncode != 0 and word in r.stderr and "Traceback" not in r.stderr, r.stderr[-200:]
            except subprocess.TimeoutExpired:
                return False, "it started and kept running"
        check("a key socket in /tmp is refused at start (it could be taken over first)", *refused({"key_socket": "/tmp/yawn-test-squat.sock"}, "refusing"))
        check("an unknown setting is refused at start, with its name", *refused({"idle_stop": 5}, "idle_stop"))
        check("a config without models is refused at start, without a traceback", *refused({"models": {}}, "models"))
        slow = json.load(open(os.path.join(W, "edge.json")))["models"]["slow"]
        check("a number written as a string is refused at start, with its name", *refused({"poll_s": "5"}, "poll_s"))
        r = subprocess.run([sys.executable, "-m", "yawn_slurm.gateway", os.path.join(W, "bad.json"), "--check"], env=ENV, cwd=W,
                           capture_output=True, text=True, timeout=10)
        check("a number written as a string: --check refuses it too",
              r.returncode != 0 and "poll_s" in r.stderr and "Traceback" not in r.stderr,
              r.stdout[-200:] + r.stderr[-200:])
        check("a timeout of 0 is refused at start", *refused({"backend_timeout_s": 0}, "backend_timeout_s"))
        check("a number written as a string is refused at start", *refused({"hold_s": "5"}, "hold_s"))
        check("slots, no longer a setting (a job's server says its number), is refused at start, saying where it comes from now",
              *refused({"models": {"slow": {**slow, "slots": 4}}}, "comes from its job script (vLLM: --max-num-seqs)"))
        check("hold_s 0 (no holding while the job starts) is refused at start", *refused({"hold_s": 0}, "hold_s"))
        check("a list of listen addresses is refused at start (one TCP address)", *refused({"listen": [f"127.0.0.1:{BASE + 6}"]}, "listen"))
        check("a config without key_socket is refused at start (keys come from the kernel's word on who asks)",
              *refused({"key_socket": None}, "key_socket"))
        check("a unix: listen address is refused at start (compute nodes register over TCP)", *refused({"listen": f"unix:{W}/x.sock"}, "HOST:PORT"))
        check("a model's number written as a string is refused at start", *refused({"models": {"slow": {**slow, "start_timeout_s": "2"}}},
                                                                                   "start_timeout_s"))
        check("a model without a job script path is refused at start", *refused({"models": {"slow": {**slow, "sbatch": None}}}, "sbatch"))
        check("Slurm commands are not configured (found on PATH): a `slurm` setting is refused", *refused({"slurm": {"squeue": "squeue"}}, "slurm"))
        check("settings that rewrote the replies are gone (refused at start, by name)",
              refused({"messages": {"loading": "wait"}}, "messages")[0] and refused({"busy_hint": "x"}, "busy_hint")[0])
        check("a url without http:// is refused at start", *refused({"url": "192.0.2.10:8080"}, "url"))
        check("an IPv6 listen address is refused at start, saying so", *refused({"listen": f"::1:{BASE + 6}"}, "IPv6"))
        check("a port out of range is refused at start", *refused({"listen": "127.0.0.1:99999"}, "1-65535"))
        check("an address already in use is refused at start, with the address",
              *refused({"listen": f"127.0.0.1:{GWPORT}"}, f"127.0.0.1:{GWPORT}"))
        kp = os.path.join(W, "keys.json")
        keys_before = open(kp).read()
        json.dump({k: u for k, u in json.loads(keys_before).items() if u != ME}, open(kp, "w"))  # this user has no key now
        refusal = refused({"key_socket": SOCK}, "listening on it")
        time.sleep(1)
        mine = [k for k, u in json.load(open(kp)).items() if u == ME]
        open(kp, "w").write(keys_before)
        check("a second gateway does not take over the key socket either, and looking there makes no key", refusal[0] and not mine,
              f"{refusal} {mine}")
        long_sock = os.path.join(W, "k" * 120 + ".sock")
        check("a key socket that cannot be opened (path too long) stops the start: no gateway that hands out no keys",
              *refused({"key_socket": long_sock}, "key_socket"))
        r = subprocess.run([sys.executable, "-m", "yawn_slurm.gateway", os.path.join(W, "bad.json"), "--check"], env=ENV, cwd=W,
                           capture_output=True, text=True, timeout=10)
        check("a key socket path too long: --check refuses it too", r.returncode != 0 and "at most 107" in r.stdout, r.stdout[-300:])

        # ---- the key socket keeps serving after running out of file descriptors for a while ----
        k2 = os.path.join(W, "k2.sock")
        c = {**json.load(open(os.path.join(W, "edge.json"))), "listen": f"127.0.0.1:{BASE + 6}", "key_socket": k2}
        json.dump(c, open(os.path.join(W, "fd.json"), "w"))
        limited = ("import os, resource, sys; r = resource.RLIMIT_NOFILE; resource.setrlimit(r, (48, resource.getrlimit(r)[1]));"
                   " os.execv(sys.executable, [sys.executable, '-m', 'yawn_slurm.gateway', sys.argv[1]])")  # 48 file descriptors
        fdgw = subprocess.Popen([sys.executable, "-c", limited, os.path.join(W, "fd.json")], env=ENV, cwd=place("fd"),
                                stderr=subprocess.PIPE, text=True)
        held = []
        try:
            for _ in range(50):
                if os.path.exists(k2):
                    break
                time.sleep(0.1)
            time.sleep(0.5)
            for _ in range(80):  # more connections than it has descriptors for
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(0.5)
                try:
                    s.connect(k2)
                except OSError:
                    s.close()
                    break
                held.append(s)
            time.sleep(2)
            for s in held:
                s.close()
            time.sleep(2)
            got = subprocess.run([sys.executable, "-m", "yawn_slurm.key"], env={**ENV, "YAWN_SOCKET": k2}, capture_output=True,
                                 text=True).stdout.strip()  # from this gateway's own key socket
        finally:
            fdgw.terminate()
            try:
                err = fdgw.communicate(timeout=10)[1]
            except subprocess.TimeoutExpired:
                fdgw.kill()
                err = fdgw.communicate()[1]
        check("out of file descriptors for a while: the key socket says so in the log and serves keys again afterwards",
              "key socket:" in err and got.startswith("yawn-"), got[:120] + " | " + err[-200:])


        # ---- the keys file ----
        kp = os.path.join(W, "keys.json")
        good = open(kp).read()
        open(kp, "w").write("{broken")
        code, _, b = req("m1")
        newkey = tool("llm-key", "--new")
        still = open(kp).read()
        open(kp, "w").write(good)
        check("broken keys file: the keys read before still work", code == 200, f"{code} {b[:100]}")
        check("broken keys file: llm-key reports an error and nothing is overwritten", "yawn-" not in newkey and still == "{broken", newkey[:120])
        check("keys file restored: everyone's key is still valid", req("m1")[0] == 200 and req("m1", key=k1)[0] == 200)

        # ---- prefix-cache privacy: every user gets their own cache salt on the shared model ----
        def salt(key, extra=None):
            return json.loads(req("m1", key=key, extra=extra)[2]).get("seen_cache_salt")
        a1, a2, b1 = salt("k-alice"), salt("k-alice"), salt("k-bob")
        ac, bc = salt("k-alice", {"cache_salt": "mine"}), salt("k-bob", {"cache_salt": "mine"})
        check("cache salt: same for one user, different between users, set even if the client sends none", a1 and a1 == a2 and a1 != b1, f"{a1} {a2} {b1}")
        check("cache salt: a client-chosen salt is never passed on as is and cannot cross users", ac not in ("mine", a1) and ac != bc, f"{ac} {bc}")

        # ---- clients that hang up ----
        wait_ok("q")
        ts = [threading.Thread(target=req, args=("q",)) for _ in range(2)]  # fill both slots for about 1 s
        [t.start() for t in ts]
        time.sleep(0.2)
        raw(GWPORT, post_raw("/v1/chat/completions", {"model": "q", "messages": []}, key="k-bob"), close_after=0.3)
        [t.join() for t in ts]
        time.sleep(1.5)
        bob = [r for r in ledger() if r["user"] == "bob" and r["model"] == "q"][-1]
        check("client hangs up in the queue: logged as client_gone, never sent, nothing booked",
              bob["status"] == "client_gone" and bob.get("billed") is None, str(bob))
        wait_ok("m2")
        n0 = int(fs("count"))
        raw(GWPORT, post_raw("/v1/chat/completions", {"model": "m2", "messages": [], "stream": True}), close_after=1.0)
        time.sleep(1.5)
        last = [r for r in ledger() if r["model"] == "m2"][-1]
        code, _, _ = req("m2")
        check("client hangs up mid-stream: client_gone, partly booked, the model still answers at once",
              last["status"] == "client_gone" and 0 < last["billed"] < 3 and code == 200 and int(fs("count")) == n0, f"{last} {code}")

        # ---- state files that are valid JSON but not what the gateway writes ----
        oddd = place("odd")
        odd_text = '{"t": 0, "usage": [1]}'
        open(os.path.join(oddd, "usage.json"), "w").write(odd_text)
        c = {**json.load(open(os.path.join(W, "edge.json"))), "listen": f"127.0.0.1:{BASE + 6}", "key_socket": os.path.join(W, "odd-key.sock")}
        json.dump(c, open(os.path.join(W, "odd.json"), "w"))
        odd = subprocess.Popen([sys.executable, "-m", "yawn_slurm.gateway", os.path.join(W, "odd.json")], env=ENV, cwd=oddd,
                               stderr=subprocess.PIPE, text=True)
        try:
            err = odd.communicate(timeout=20)[1]
        except subprocess.TimeoutExpired:  # it started
            odd.kill()
            err = "(still running) " + odd.communicate()[1]
        check("a usage file that is there but not what the gateway writes: it does not start (going on would write over each user's"
              " recorded use), says how to go on, and leaves the file as it was",
              odd.returncode not in (0, None) and "cannot be read" in err and "move it away" in err and "Traceback" not in err
              and open(os.path.join(oddd, "usage.json")).read() == odd_text, f"{odd.returncode} {err[-300:]}")


        # ---- the fair-share calculation of the settling role (settle.py), in this process ----
        import importlib.util
        spec = importlib.util.spec_from_file_location("settle", os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"))
        settlemod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(settlemod)
        sample = ("Account|User|RawShares|NormShares|RawUsage|NormUsage|EffectvUsage|FairShare|LevelFS|GrpTRESMins|TRESRunMins\n"
                  "root|||0.000000|60||1.000000||||\n hpc||1|1.000000|60|1.000000|1.000000||1.000000||\n"
                  "  hpc|alice|1|0.500000|0|0.0|0.0|1.000000|inf||\n  hpc|bob|1|0.500000|60|1.0|1.0|0.500000|0.500000||\n")
        tab = settlemod.table(settlemod.parse_sshare(sample), {"alice": 120.0}, 10000)
        check("settle: alice's use moves her behind bob (weight 10000)", tab == {("alice", "hpc"): -5000, ("bob", "hpc"): 5000}, str(tab))
        import contextlib
        import io
        err_ = io.StringIO()
        try:
            with contextlib.redirect_stderr(err_):
                settlemod.parse_sshare(sample + sample.splitlines()[-1] + "\n")  # (bob's association shown twice)
            why_dup = "read"
        except ValueError as e:
            why_dup = str(e)
        check("settle: the reason it stops (which the facts show every user) names no account or user; its own output does",
              "an association twice" in why_dup and "bob" not in why_dup and "hpc" not in why_dup and "hpc/bob" in err_.getvalue(),
              f"{why_dup} | {err_.getvalue()}")
        two = (sample.splitlines()[0] + "\nroot|||0.000000|60||1.000000||||\n hpc||1|0.500000|60|1.000000|1.000000||0.500000||\n"
               "  hpc|alice|1|0.500000|0|0.0|0.0|1.000000|inf||\n  hpc|bob|1|0.500000|60|1.0|1.0|0.500000|0.500000||\n"
               " labx||1|0.500000|0|0.0|0.0||inf||\n  labx|alice|1|1.000000|0|0.0|0.0|1.000000|inf||\n")
        tab = settlemod.table(settlemod.parse_sshare(two), {"alice": 120.0}, 10000, {"alice": "labx", "bob": "hpc"})
        check("settle: the use goes to the user's default account (alice's: labx), not to her first association",
              tab.get(("alice", "labx"), 0) < 0 and tab.get(("alice", "hpc"), 0) >= 0, str(tab))

        def fair_tree_basics():  # Fair Tree on small trees, by hand: ranks, the settled delta, ties, two accounts, the default account
            t = "Account|User|RawShares|NormShares|RawUsage|FairShare\n"
            flat = t + "root|||0|60|\n hpc||1|1|60|\n  hpc|u0|1|0.25|0|1.0\n  hpc|u10|1|0.25|10|0.75\n  hpc|u20|1|0.25|20|0.5\n  hpc|u30|1|0.25|30|0.25\n"
            r = settlemod.parse_sshare(flat)
            f = {k[2]: v for k, v in settlemod.fair_tree(r).items()}
            assert f == {"u0": 1.0, "u10": 0.75, "u20": 0.5, "u30": 0.25}, f
            f2 = {k[2]: v for k, v in settlemod.fair_tree(r, {"u10": 15}).items()}
            assert f2 == {"u0": 1.0, "u20": 0.75, "u10": 0.5, "u30": 0.25}, f2
            assert settlemod.table(r, {"u10": 15}, 10000) == {("u10", "hpc"): -2500, ("u20", "hpc"): 2500}
            assert {k[2]: v for k, v in settlemod.fair_tree(r).items()} == f  # no state left behind
            # invariant: base priority + delta == priority with the use counted as usage
            W = 10000
            d = settlemod.table(r, {"u10": 15, "u0": 40}, W)
            for u, fnew in {k[2]: v for k, v in settlemod.fair_tree(r, {"u10": 15, "u0": 40}).items()}.items():
                assert round(W * f[u]) + d.get((u, "hpc"), 0) == round(W * fnew), u
            ties = t + "root|||0|30|\n hpc||1|1|30|\n  hpc|a|1|0.25|0|\n  hpc|b|1|0.25|0|\n  hpc|c|1|0.25|10|\n  hpc|d|1|0.25|20|\n"
            f = {k[2]: v for k, v in settlemod.fair_tree(settlemod.parse_sshare(ties)).items()}
            assert f == {"a": 1.0, "b": 1.0, "c": 0.5, "d": 0.25}, f
            two = t + ("root|||0|150|\n A||1|0.5|100|\n  A|a1|1|0.5|80|\n  A|a2|1|0.5|20|\n B||1|0.5|50|\n  B|b1|1|1|50|\n")
            f = {k[2]: v for k, v in settlemod.fair_tree(settlemod.parse_sshare(two)).items()}
            assert f == {"b1": 1.0, "a2": 2 / 3, "a1": 1 / 3}, f
            # enough service use by b1 flips the accounts: A's users move ahead of b1
            f = {k[2]: v for k, v in settlemod.fair_tree(settlemod.parse_sshare(two), {"b1": 200}).items()}
            assert f == {"a2": 1.0, "a1": 2 / 3, "b1": 1 / 3}, f
            # a user in two accounts: the service use is booked to their default account, else to their first in sshare's order
            both = t + ("root|||0|100|\n A||1|0.5|60|\n  A|x|1|0.5|10|\n  A|y|1|0.5|50|\n B||1|0.5|40|\n  B|x|1|0.5|30|\n  B|z|1|0.5|10|\n")
            in_a = {("y", "A"): 2500, ("x", "A"): -2500}
            in_b = {("z", "B"): -5000, ("x", "B"): -5000, ("y", "A"): 5000, ("x", "A"): 5000}
            assert settlemod.table(settlemod.parse_sshare(both), {"x": 100}, 10000, {"x": "B"}) == in_b
            assert settlemod.table(settlemod.parse_sshare(both), {"x": 100}, 10000, {"x": "A"}) == in_a == settlemod.table(settlemod.parse_sshare(both), {"x": 100}, 10000)
            return True
        try:
            basics = fair_tree_basics()
        except AssertionError as e:
            basics = f"AssertionError {e}"
        check("settle: Fair Tree on small trees (ranks; the settled delta, with base + delta = the priority with the use as usage;"
              " ties; two accounts flipping; a user in two accounts booked to their default account)", basics is True, str(basics))
        def sshare_text(rows, now=None):  # rows: (depth, account, user, RawShares, exact usage[, partition]). Printed as sshare -m
            # prints them: NormShares = RawShares / the siblings' RawShares, FairShare and LevelFS of Slurm's last priority cycle
            # (these usages; FairShare from the code tested), RawUsage of now (`now`, or the same) cut to a whole number
            rows = [r if len(r) == 6 else r + ("",) for r in rows]
            exact = settlemod.parse_sshare("Account|User|RawShares|NormShares|RawUsage|FairShare|Partition\n" + "".join(
                f"{' ' * d}{acct}|{u}|{'' if not d else rs}||{raw}||{pt}\n" for d, acct, u, rs, raw, pt in rows))
            fs = settlemod.fair_tree(exact)
            parent = [max((j for j in range(i) if rows[j][0] == rows[i][0] - 1), default=None) for i in range(len(rows))]
            out = ["Account|User|RawShares|NormShares|RawUsage|FairShare|LevelFS|Partition"]
            for i, (d, acct, u, rs, raw, pt) in enumerate(rows):
                p = parent[i]
                sh = 0.0 if p is None else rs / sum(rows[j][3] for j in range(len(rows)) if parent[j] == p)
                lfs = "" if p is None else ("inf" if raw == 0 else f"{sh / (raw / rows[p][4]):f}")
                shown = (now or {}).get((acct, u, pt), raw)
                out.append(f"{' ' * d}{acct}|{u}|{'' if not d else rs}|{sh:f}|{int(shown)}|{fs.get((0, acct, u, pt), '') if u else ''}|{lfs}|{pt}")
            return "\n".join(out) + "\n"

        def mgr_text(rows, now=None):  # slurmctld's records, as `scontrol show assoc_mgr flags=assoc` prints them (usage of now)
            rows = [r if len(r) == 6 else r + ("",) for r in rows]
            return "".join(f"ClusterName=c1 Account={a_} UserName={u_ + '(1000)' if u_ else ''} Partition={pt} Priority=0 ID=1\n"
                           f"    UsageRaw/Norm/Efctv={(now or {}).get((a_, u_, pt), r_):.2f}/0.00/0.00\n" for _, a_, u_, _, r_, pt in rows)
        trunc = sshare_text([(0, "root", "", 0, 10.7), (1, "hpc", "", 1, 10.4), (2, "hpc", "p0", 1, 0.0),
                             (2, "hpc", "p4", 1, 0.4), (2, "hpc", "p10", 1, 10.0), (1, "labz", "", 1, 0.3),
                             (2, "labz", "z1", 1, 0.3), (1, "laby", "", 1, 0.0), (2, "laby", "y1", 1, 0.0)])
        tr = settlemod.parse_sshare(trunc)
        settlemod.fair_tree(tr)
        check("settle: a usage that decayed below 1 (sshare prints 0) is rebuilt from LevelFS, so Slurm's fair-share is reproduced"
              " (p4 below p0, who used nothing; account labz, which used 0.3, below laby, which used nothing)",
              all(abs(x.fs - x.reported) < 2e-6 for x in settlemod.users(tr)), str([(x.user, x.raw, x.fs, x.reported) for x in settlemod.users(tr)]))
        big = sshare_text([(0, "root", "", 0, 6000001.0), (1, "hpc", "", 1, 6000001.0), (2, "hpc", "x", 1, 3000000.0),
                           (2, "hpc", "y", 1, 3000001.0)])
        bt = settlemod.parse_sshare(big)
        settlemod.fair_tree(bt)
        rows = [(0, "root", "", 0, 1000.0), (1, "hpc", "", 1, 1000.0), (2, "hpc", "x", 1, 100.30), (2, "hpc", "y", 1, 100.31),
                (2, "hpc", "z", 9998, 799.39)]
        fine = settlemod.parse_sshare(sshare_text(rows), settlemod.assoc_usage(mgr_text(rows)))
        settlemod.fair_tree(fine)
        check("settle: where slurmctld's record (two decimals) is finer than RawUsage and LevelFS, it is used (x 100.30 and y 100.31:"
              " the same RawUsage and LevelFS, told apart by the record)", all(abs(x.fs - x.reported) < 2e-6 for x in settlemod.users(fine)),
              str([(x.user, x.raw, x.fs, x.reported) for x in settlemod.users(fine)]))
        check("settle: above a million the usage is RawUsage (more exact there than LevelFS's six decimals: x and y print the same"
              " LevelFS, 1.000000, but differ by one)", all(abs(x.fs - x.reported) < 2e-6 for x in settlemod.users(bt)),
              str([(x.user, x.raw, x.fs, x.reported) for x in settlemod.users(bt)]))

        prow = [(0, "root", "", 0, 550.0), (1, "hpc", "", 1, 550.0), (2, "hpc", "alice", 1, 100.0),
                (2, "hpc", "alice", 1, 150.0, "p2"), (2, "hpc", "bob", 1, 300.0)]
        pr = settlemod.reproducing(sshare_text(prow), {})
        ptab = settlemod.table(pr, {"alice": 400.0}, 10000) if pr else None
        check("settle: an association for one partition is a user of its own in Fair Tree (sshare -m): alice's use goes to her plain"
              " association (-6667), her p2 association and bob move up (+3333 each)",
              ptab == {("alice", "hpc"): -6667, ("alice", "hpc", "p2"): 3333, ("bob", "hpc"): 3333}, str(ptab))
        drow = [(0, "root", "", 0, 300000.0), (1, "hpc", "", 1, 300000.0), (2, "hpc", "x", 1, 100000.0), (2, "hpc", "y", 1, 200000.0)]
        later = {("root", "", ""): 500000.0, ("hpc", "", ""): 500000.0, ("hpc", "x", ""): 300000.0}  # a job of x ended since Slurm's last cycle
        dr = settlemod.reproducing(sshare_text(drow, later), settlemod.assoc_usage(mgr_text(drow, later)))
        check("settle: between Slurm's priority cycles (a job of x ended: the usage of now ranks x below y, FairShare still above), the"
              " reading of LevelFS alone, of the same cycle as FairShare, is the one used (x below y: their usages in the ratio of"
              " that cycle, 1 to 2)", dr is not None and abs(next(x_.raw for x_ in settlemod.users(dr) if x_.user == "x") * 2
                                                      - next(x_.raw for x_ in settlemod.users(dr) if x_.user == "y")) < 0.01,
              str(dr and [(x_.user, x_.raw) for x_ in settlemod.users(dr)]))

        trow = [(0, "root", "", 0, 250000.01), (1, "hpc", "", 1, 250000.01), (2, "hpc", "a", 3, 100000.00), (2, "hpc", "b", 3, 100000.01),
                (2, "hpc", "c", 4, 50000.0)]
        tlater = {("root", "", ""): 350000.01, ("hpc", "", ""): 350000.01, ("hpc", "c", ""): 150000.0}  # a job of c ended since the cycle
        tt = sshare_text(trow, tlater)
        tied = settlemod.reproducing(tt, settlemod.assoc_usage(mgr_text(trow, tlater)))
        check("settle: between Slurm's cycles, siblings whose LevelFS prints alike (a and b: 0.750000) are put in the order of"
              " slurmctld's records, as Slurm has them", tt.count("|0.750000|") == 2 and tied is not None, tt)
        # (by hand) a has RawShares 1, b 2; at Slurm's last cycle a used 100000.00, b 199999.99, c 50000.00 (the root 349999.99):
        # LevelFS a 0.25 / (100000 / 349999.99) = 0.875, b 0.875000022, c 1.75; Fair Tree: c 3/3, b 2/3, a 1/3. Since then a job
        # of c ended (c 150000.00, the root 449999.99), so the records rank c last, and a and b print the same LevelFS
        uneq = ("Account|User|Partition|RawShares|NormShares|RawUsage|FairShare|LevelFS\nroot||||0.000000|449999||\n"
                " hpc|||1|1.000000|449999||1.000000\n  hpc|a||1|0.250000|100000|0.333333|0.875000\n"
                "  hpc|b||2|0.500000|199999|0.666667|0.875000\n  hpc|c||1|0.250000|150000|1.000000|1.750000\n")
        uneq_mgr = "".join(f"ClusterName=c1 Account={a_} UserName={u_} Partition= ID=1\n    UsageRaw/Norm/Efctv={r_}/0.00/0.00\n" for a_, u_, r_ in
                           (("root", "", "449999.99"), ("hpc", "", "449999.99"), ("hpc", "a(1)", "100000.00"), ("hpc", "b(2)", "199999.99"),
                            ("hpc", "c(3)", "150000.00")))
        ut = settlemod.reproducing(uneq, settlemod.assoc_usage(uneq_mgr))
        check("settle: siblings whose LevelFS prints alike but whose RawShares differ (a 1, b 2) are put in the order Slurm has them,"
              " of their usage over their RawShares (b above a, though b used more)",
              ut is not None and {u_.user: round(u_.fs, 6) for u_ in settlemod.users(ut)} == {"a": 0.333333, "b": 0.666667, "c": 1.0},
              str(ut and [(u_.user, u_.raw, u_.fs) for u_ in settlemod.users(ut)]))
        # (by hand) RawShares a 1, b 6 (NormShares 1/7 and 6/7, printed 0.142857 and 0.857143); usage a 100000.00, b 600000.30:
        # a's usage over its shares (700000) is below b's (700000.35), so a ranks above b (1, 1/2), which the printed NormShares,
        # rounded the other way, would turn round
        norm = ("Account|User|Partition|RawShares|NormShares|RawUsage|FairShare|LevelFS\nroot||||0.000000|700000||\n"
                " hpc|||1|1.000000|700000||1.000000\n  hpc|a||1|0.142857|100000|1.000000|1.000000\n"
                "  hpc|b||6|0.857143|600000|0.500000|1.000000\n")
        norm_mgr = "".join(f"ClusterName=c1 Account={a_} UserName={u_} Partition= ID=1\n    UsageRaw/Norm/Efctv={r_}/0.00/0.00\n" for a_, u_, r_ in
                           (("root", "", "700000.30"), ("hpc", "", "700000.30"), ("hpc", "a(1)", "100000.00"), ("hpc", "b(2)", "600000.30")))
        nt = settlemod.parse_sshare(norm, settlemod.assoc_usage(norm_mgr))
        settlemod.fair_tree(nt)
        check("settle: the shares are RawShares over the siblings' RawShares, as Slurm has them (the printed NormShares has six"
              " decimals): the reading of the records gives Slurm's FairShare (a above b)",
              {u_.user: u_.fs for u_ in settlemod.users(nt)} == {"a": 1.0, "b": 0.5}, str([(u_.user, u_.shares_norm, u_.fs) for u_ in settlemod.users(nt)]))

        def real(rows, recs):  # Slurm's own output: sshare -a -l -m -P (its first ten columns) and slurmctld's records
            return ("Account|User|Partition|RawShares|NormShares|RawUsage|NormUsage|EffectvUsage|FairShare|LevelFS\n" + rows,
                    "".join(f"ClusterName=test Account={a_} UserName={u_} Partition= Priority=0 ID=1\n    UsageRaw/Norm/Efctv={r_}/0.00/0.00\n"
                            for a_, u_, r_ in (r.split() if r.count(" ") == 2 else r.split()[:1] + [""] + r.split()[1:] for r in recs)))
        # (read on a test cluster with Slurm 26.05.1) account labp under labx has Fairshare=parent; dave is in labx and in
        # labp. Fair Tree puts labp's children with labx's: dave's two associations, both unused, tie (1.0, as root and service do)
        p0 = real("root||||0.000000|13024||1.000000||\n root|root||1|0.250000|0|0.000000|0.000000|1.000000|inf\n"
                  " hpc|||1|0.250000|13024|1.000000|1.000000||0.250000\n  hpc|alice||1|0.500000|6392|0.490834|0.490834|0.285714|1.018674\n"
                  "  hpc|bob||1|0.500000|6631|0.509166|0.509166|0.142857|0.981999\n labx|||1|0.250000|0|0.000000|0.000000||inf\n"
                  "  labx|dave||1|0.500000|0|0.000000|0.000000|1.000000|inf\n  labp|||parent|0.250000|0|0.000000|0.000000||\n"
                  "   labp|dave||1|0.500000|0|0.000000|0.000000|1.000000|inf\n service|||1|0.250000|0|0.000000|0.000000||inf\n"
                  "  service|llm||1|0.500000|0|0.000000|0.000000|1.000000|inf\n  service|yawnset||1|0.500000|0|0.000000|0.000000|1.000000|inf\n",
                  ["root 13024.20", "root root(0) 0.00", "hpc 13024.20", "hpc alice(30033) 6392.72", "hpc bob(30034) 6631.47", "labx 0.00",
                   "labx dave(30035) 0.00", "labp 0.00", "labp dave(30035) 0.00", "service 0.00", "service llm(30036) 0.00",
                   "service yawnset(30037) 0.00"])
        pt0 = settlemod.reproducing(p0[0], settlemod.assoc_usage(p0[1]))
        check("settle: under an account with Fairshare=parent, Slurm's output is reproduced (Fair Tree puts its children with its"
              " parent's: dave's associations in labx and in labp tie)", pt0 is not None, p0[0])
        # then dave ran a job in labp (1207.83) and a longer one in labx (1607.93): labp's dave is compared with labx's dave, with
        # usage over labx's, and ranks above (0.571429 and 0.428571); counted inside labp, he would rank below
        p1 = real("root||||0.000000|15836||1.000000||\n root|root||1|0.250000|0|0.000000|0.000000|1.000000|inf\n"
                  " hpc|||1|0.250000|13021|0.822202|0.822202||0.304062\n  hpc|alice||1|0.500000|6391|0.403565|0.490834|0.285714|1.018674\n"
                  "  hpc|bob||1|0.500000|6629|0.418637|0.509166|0.142857|0.981999\n labx|||1|0.250000|2815|0.177798|0.177798||1.406089\n"
                  "  labx|dave||1|0.500000|1607|0.101531|0.571046|0.428571|0.875586\n  labp|||parent|0.250000|1207|0.076267|0.428954||\n"
                  "   labp|dave||1|0.500000|1207|0.076267|0.428954|0.571429|1.165627\n service|||1|0.250000|0|0.000000|0.000000||inf\n"
                  "  service|llm||1|0.500000|0|0.000000|0.000000|1.000000|inf\n  service|yawnset||1|0.500000|0|0.000000|0.000000|1.000000|inf\n",
                  ["root 15836.82", "root root(0) 0.00", "hpc 13021.06", "hpc alice(30033) 6391.18", "hpc bob(30034) 6629.88", "labx 2815.76",
                   "labx dave(30035) 1607.93", "labp 1207.83", "labp dave(30035) 1207.83", "service 0.00", "service llm(30036) 0.00",
                   "service yawnset(30037) 0.00"])
        p1x = settlemod.assoc_usage(p1[1])
        both = []
        for kw in (dict(exact=p1x), dict(exact=p1x, snapshot=True)):
            r_ = settlemod.parse_sshare(p1[0], **kw)
            settlemod.fair_tree(r_)
            both.append((all(abs(u_.fs - u_.reported) <= 2e-6 for u_ in settlemod.users(r_)),
                         round(next(u_.raw for u_ in settlemod.users(r_) if u_.account == "labp"), 1)))
        check("settle: under an account with Fairshare=parent, with use: Slurm's output is reproduced by both readings (labp's dave"
              " compared with labx's, his usage from LevelFS over labx's: 1207.8)", both == [(True, 1207.8), (True, 1207.8)], str(both))
        # (read on a test cluster with Slurm 26.05.1) unused accounts ta (alice with Fairshare=0, bob) and tb (dave) tie with service and
        # root's user: tb starts tied with ta's last rank (dave 0.666667 as alice, not 1.0); under labx, lp1 and lp2 inside it both have
        # Fairshare=parent and dave in lp2 used 1207.96; bob has Fairshare=parent in labx, alice is unused there
        p2 = real("root||||0.000000|19436||1.000000||\n root|root||1|0.166667|0|0.000000|0.000000|1.000000|inf\n"
                  " hpc|||1|0.166667|15415|0.793120|0.793120||0.210140\n  hpc|alice||1|0.500000|8792|0.452340|0.570329|0.083333|0.876687\n"
                  "  hpc|bob||1|0.500000|6623|0.340781|0.429671|0.166667|1.163681\n labx|||1|0.166667|4021|0.206880|0.206880||0.805622\n"
                  "  labx|alice||1|0.333333|0|0.000000|0.000000|0.500000|inf\n  labx|bob||parent|0.166667|0|0.000000|0.000000|0.500000|\n"
                  "  labx|dave||1|0.333333|1606|0.082649|0.399502|0.250000|0.834373\n  lp1|||parent|0.166667|1207|0.062148|0.300404||\n"
                  "   lp2|||parent|0.166667|1207|0.062148|0.300404||\n    lp2|dave||1|0.333333|1207|0.062148|0.300404|0.333333|1.109616\n"
                  " service|||1|0.166667|0|0.000000|0.000000||inf\n  service|llm||1|0.500000|0|0.000000|0.000000|1.000000|inf\n"
                  "  service|yawnset||1|0.500000|0|0.000000|0.000000|1.000000|inf\n ta|||1|0.166667|0|0.000000|0.000000||inf\n"
                  "  ta|alice||0|0.000000|0|0.000000|0.000000|0.666667|0.000000\n  ta|bob||1|1.000000|0|0.000000|0.000000|1.000000|inf\n"
                  " tb|||1|0.166667|0|0.000000|0.000000||inf\n  tb|dave||1|1.000000|0|0.000000|0.000000|0.666667|inf\n",
                  ["root 19436.91", "root root(0) 0.00", "hpc 15415.81", "hpc alice(30033) 8792.08", "hpc bob(30034) 6623.73", "labx 4021.10",
                   "labx alice(30033) 0.00", "labx bob(30034) 0.00", "labx dave(30035) 1606.44", "lp1 1207.96", "lp2 1207.96",
                   "lp2 dave(30035) 1207.96", "service 0.00", "service llm(30036) 0.00", "service yawnset(30037) 0.00", "ta 0.00",
                   "ta alice(30033) 0.00", "ta bob(30034) 0.00", "tb 0.00", "tb dave(30035) 0.00"])
        p2x = settlemod.assoc_usage(p2[1])
        both2 = []
        for kw in (dict(exact=p2x), dict(exact=p2x, snapshot=True)):
            r_ = settlemod.parse_sshare(p2[0], **kw)
            settlemod.fair_tree(r_)
            both2.append((all(abs(u_.fs - u_.reported) <= 2e-6 for u_ in settlemod.users(r_)),
                          round(next(u_.raw for u_ in settlemod.users(r_) if u_.account == "lp2"))))
        check("settle: Slurm's own output with tied unused accounts (one with a RawShares 0 user), accounts with Fairshare=parent inside"
              " each other and a user with Fairshare=parent is reproduced by both readings (dave's usage in lp2 from LevelFS: 1208)",
              both2 == [(True, 1208), (True, 1208)], str(both2))
        # (by hand, following fair_tree.c) user r and account A tie at the root (shares 1 and 1, usage 40 and 40), so A's level starts
        # tied with r; under A, a1 used 30 and ap1, in Ap with Fairshare=parent, 10: LevelFS ap1 2.0, a1 0.667, Ap NO_VAL. Slurm
        # sorts Ap first, and Ap takes the tie: ap1 2/3, not r's 1, and a1 1/3
        nv = settlemod.parse_sshare("Account|User|RawShares|NormShares|RawUsage|FairShare\nroot|||0|80|\n root|r|1|0.5|40|\n"
                                    " A||1|0.5|40|\n  A|a1|1|0.5|30|\n  Ap||parent|0.5|10|\n   Ap|ap1|1|0.5|10|\n")
        nf = {k[2]: round(v, 6) for k, v in settlemod.fair_tree(nv).items()}
        check("settle: an account with Fairshare=parent ranks as Slurm's NO_VAL among its siblings (first, where none is unused), so it"
              " takes a tie its level starts with", nf == {"r": 1.0, "ap1": 0.666667, "a1": 0.333333}, str(nf))
        # (by hand, following fair_tree.c: _count_tied_accounts stops at the next account, so tied accounts are not merged, though
        # Slurm's comment and documentation say they are; each next one starts tied with the last rank given)
        # 1: A and B used 40 each (LevelFS 1.0): A gives a2 4/4, a1 3/4; B starts tied: b1 and b2 3/4 (merged, a1 would be 1/4)
        # 2: A and B unused (inf), a0 has RawShares 0: A gives a1 4/4, a0 3/4; B starts tied: b1 3/4 (merged: 4/4); C's c1 1/4
        H_ = "Account|User|RawShares|NormShares|RawUsage|FairShare\n"
        at1 = settlemod.fair_tree(settlemod.parse_sshare(H_ + "root|||0|80|\n A||1|0.5|40|\n  A|a1|1|0.5|30|\n  A|a2|1|0.5|10|\n"
                                                         " B||1|0.5|40|\n  B|b1|1|0.5|20|\n  B|b2|1|0.5|20|\n"))
        at2 = settlemod.fair_tree(settlemod.parse_sshare(H_ + "root|||0|50|\n C||1|0.3|50|\n  C|c1|1|1|50|\n A||1|0.3|0|\n  A|a1|1|1|0|\n"
                                                         "  A|a0|0|0|0|\n B||1|0.3|0|\n  B|b1|1|1|0|\n"))
        at = ({k[2]: round(v, 6) for k, v in at1.items()}, {k[2]: round(v, 6) for k, v in at2.items()})
        check("settle: sibling accounts with the same LevelFS are ranked one after the other, as Slurm 26.05.1 does (not merged): the"
              " next starts tied with the last rank given (also an unused account after one with a RawShares 0 user)",
              at == ({"a1": 0.75, "a2": 1.0, "b1": 0.75, "b2": 0.75}, {"c1": 0.25, "a1": 1.0, "a0": 0.75, "b1": 0.75}), str(at))
        # (by hand) under A: a1 used 10, p 30 in P2 inside P1 (both Fairshare=parent), q has Fairshare=parent (used 5), z none. All are
        # put with A's children; shares a1, p, z 1/3 each (q, P1, P2 none). LevelFS q inf (Fairshare=parent), z inf, P1 and P2 NO_VAL,
        # a1 1/3 / (10/45) = 1.5, p 0.5: q and z 4/4, a1 2/4, p 1/4
        ns_ = settlemod.fair_tree(settlemod.parse_sshare(H_ + "root|||0|45|\n A||1|1|45|\n  A|a1|1|0.3|10|\n  P1||parent|0|30|\n"
                                                         "   P2||parent|0|30|\n    P2|p|1|0.3|30|\n  A|q|parent|0|5|\n  A|z|1|0.3|0|\n"))
        ns_ = {k[2]: round(v, 6) for k, v in ns_.items()}
        check("settle: Fairshare=parent on accounts inside each other, and on a user: put with the nearest ancestor's children that has"
              " not; such a user ranks as unused", ns_ == {"a1": 0.5, "p": 0.25, "q": 1.0, "z": 1.0}, str(ns_))
        try:
            settlemod.parse_sshare(H_)
            noroot = "no error"
        except Exception as e:  # noqa: BLE001 (any other error is a failure)
            noroot = repr(e)
        check("settle: sshare with no associations (its header alone) is not read", "ValueError('sshare printed no associations')" == noroot, noroot)
        du = os.path.join(W, "decay-usage.json")
        json.dump({"t": time.time() - 10.0, "usage": {"x": 100.0}}, open(du, "w"))
        dk = settlemod.read_usage(du, 10.0)[0]["x"]
        check("settle: the usage file's use is decayed as Slurm decays usage (1 - 0.693 / half-life a second: 10 s at a half-life of"
              " 10 s leaves 48.75, not 50)", 48.6 < dk < 48.9, str(dk))
        # (by hand, following fair_tree.c) under A (used 10): a1 used 10; X inside P (Fairshare=parent) and Y are unused and tie (inf)
        # with each other: X comes first, as in sshare's rows (X is put with A's children where its row is, before Y). X gives x1 5/5
        # and x0 (RawShares 0) 4/5, Y starts tied: y1 4/5; P (NO_VAL) gives nothing, a1 2/5; C's c1 1/5
        e1 = settlemod.fair_tree(settlemod.parse_sshare(H_ + "root|||0|60|\n C||1|0.5|50|\n  C|c1|1|1|50|\n A||1|0.5|10|\n  A|a1|1|0.3|10|\n"
                                                        "  P||parent|0|0|\n   X||1|0.3|0|\n    X|x1|1|1|0|\n    X|x0|0|0|0|\n"
                                                        "  Y||1|0.3|0|\n   Y|y1|1|1|0|\n"))
        e1 = {k[2]: round(v, 6) for k, v in e1.items()}
        check("settle: tied accounts are taken in sshare's row order, also one inside an account with Fairshare=parent",
              e1 == {"c1": 0.2, "a1": 0.4, "x1": 1.0, "x0": 0.8, "y1": 0.8}, str(e1))
        # (by hand) lab-x and lab, unused, tie at the root; sshare lists lab-x first (its lineage /lab-x/ sorts before /lab/): lab-x
        # gives u1 4/4 and u0 (RawShares 0) 3/4, lab starts tied: u2 3/4; C's c1 1/4
        e2 = settlemod.fair_tree(settlemod.parse_sshare(H_ + "root|||0|50|\n C||1|0.3|50|\n  C|c1|1|1|50|\n lab-x||1|0.3|0|\n"
                                                        "  lab-x|u1|1|1|0|\n  lab-x|u0|0|0|0|\n lab||1|0.3|0|\n  lab|u2|1|1|0|\n"))
        e2 = {(k[1], k[2]): round(v, 6) for k, v in e2.items()}
        check("settle: tied accounts are taken in sshare's row order, not by name (lab-x before lab)",
              e2 == {("C", "c1"): 0.25, ("lab-x", "u1"): 1.0, ("lab-x", "u0"): 0.75, ("lab", "u2"): 0.75}, str(e2))
        # (by hand) an empty account passes its LevelFS on: spare and ta both have RawShares 0 (LevelFS 0); service (inf) gives llm 3/3,
        # C (0.5) c1 2/3, spare nothing, ta starts tied with spare: t1 2/3 (not 1/3)
        e4 = settlemod.fair_tree(settlemod.parse_sshare(H_ + "root|||0|50|\n C||1|0.5|50|\n  C|c1|1|1|50|\n service||1|0.5|0|\n"
                                                        "  service|llm|1|1|0|\n spare||0|0|0|\n ta||0|0|0|\n  ta|t1|1|1|0|\n"))
        e4 = {k[2]: round(v, 6) for k, v in e4.items()}
        check("settle: an account with no one in it still passes its LevelFS to the next sibling (a tie)",
              e4 == {"c1": 0.666667, "llm": 1.0, "t1": 0.666667}, str(e4))
        # (by hand) at Slurm's last cycle A used 100000.00, B 100000.01, C 50000 (the root 250000.01): A's and B's LevelFS both print
        # 0.833333, A is above B. Fair Tree: C (1.666667): c2 5/5, c1 4/5; A: a2 3/5, a1 2/5; B: b1 1/5. Since then a job of c1 ended
        # (c1 130000, C 150000, the root 350000.01): the records rank C last, and the reading of LevelFS alone must split A and B
        e3t = ("Account|User|Partition|RawShares|NormShares|RawUsage|FairShare|LevelFS\nroot||||0.000000|350000||\n"
               " A|||1|0.333333|100000||0.833333\n  A|a1||1|0.500000|60000|0.400000|0.833333\n  A|a2||1|0.500000|40000|0.600000|1.250000\n"
               " B|||1|0.333333|100000||0.833333\n  B|b1||1|1.000000|100000|0.200000|1.000000\n"
               " C|||1|0.333333|150000||1.666667\n  C|c1||1|0.500000|130000|0.800000|0.833333\n  C|c2||1|0.500000|20000|1.000000|1.250000\n")
        e3m = "".join(f"ClusterName=c1 Account={a_} UserName={u_} Partition= ID=1\n    UsageRaw/Norm/Efctv={r_}/0.00/0.00\n" for a_, u_, r_ in
                      (("root", "", "350000.01"), ("A", "", "100000.00"), ("A", "a1(1)", "60000.00"), ("A", "a2(2)", "40000.00"),
                       ("B", "", "100000.01"), ("B", "b1(3)", "100000.01"), ("C", "", "150000.00"), ("C", "c1(4)", "130000.00"),
                       ("C", "c2(5)", "20000.00")))
        e3 = settlemod.reproducing(e3t, settlemod.assoc_usage(e3m))
        check("settle: accounts whose LevelFS prints alike (A and B) are split too, in the order of their records over their RawShares",
              e3 is not None, e3t)
        # (by hand) the first reading takes LevelFS where it is finer than slurmctld's record: p4 used 0.004 (its record prints 0.00),
        # so it ranks below p0, who used nothing
        rows5 = [(0, "root", "", 0, 10.004), (1, "hpc", "", 1, 10.004), (2, "hpc", "p0", 1, 0.0), (2, "hpc", "p4", 1, 0.004),
                 (2, "hpc", "p10", 1, 10.0)]
        r5 = settlemod.parse_sshare(sshare_text(rows5), settlemod.assoc_usage(mgr_text(rows5)))
        settlemod.fair_tree(r5)
        check("settle: the first reading takes LevelFS where it is finer than slurmctld's record (0.004, whose record prints 0.00)",
              all(abs(x.fs - x.reported) < 2e-6 for x in settlemod.users(r5)) and abs(next(x.raw for x in settlemod.users(r5) if x.user == "p4") - 0.004) < 1e-5,
              str([(x.user, x.raw, x.fs, x.reported) for x in settlemod.users(r5)]))
        # (by hand) at Slurm's cycle x used 100000, y 200000; then a job of x ended (x 150000): x still ranks above y, so both readings
        # give Slurm's FairShare, and the first, of usage now, is the one used (x 150000; LevelFS alone would make it 116667)
        row6 = [(0, "root", "", 0, 300000.0), (1, "hpc", "", 1, 300000.0), (2, "hpc", "x", 1, 100000.0), (2, "hpc", "y", 1, 200000.0)]
        now6 = {("root", "", ""): 350000.0, ("hpc", "", ""): 350000.0, ("hpc", "x", ""): 150000.0}
        r6 = settlemod.reproducing(sshare_text(row6, now6), settlemod.assoc_usage(mgr_text(row6, now6)))
        x6 = r6 and next(x.raw for x in settlemod.users(r6) if x.user == "x")
        check("settle: where both readings give Slurm's FairShare, the first (the usage of now) is used", x6 == 150000.0, str(x6))
        check("settle: slurmctld's records are read per association, also one for one partition",
              settlemod.assoc_usage(mgr_text(prow)).get(("hpc", "alice", "p2")) == 150.0, str(settlemod.assoc_usage(mgr_text(prow))))
        try:
            settlemod.parse_sshare("Account|User|RawShares|NormShares|RawUsage|FairShare\nroot|||0|10|\n hpc||1|1|10|\n  hpc|x|1|0.5|5|0.5\n"
                                   "  hpc|x|1|0.5|5|0.5\n")
            twice = "read"
        except ValueError as e:
            twice = str(e)
        check("settle: an association shown twice (sshare's Partition column missing or renamed) is not read", "twice" in twice, twice)

        # ---- the settling role (settle.py run): each waiting job's SiteFactor, the facts, and its guards ----
        sd, sl = os.path.join(W, "settle"), os.path.join(W, "slurm")
        os.makedirs(sd, exist_ok=True)
        tree = ("Account|User|RawShares|NormShares|RawUsage|FairShare\nroot|||0|60|\n hpc||1|1|60|\n  hpc|u0|1|0.25|0|1.0\n"
                "  hpc|u10|1|0.25|10|0.75\n  hpc|u20|1|0.25|20|0.5\n  hpc|u30|1|0.25|30|0.25\n")
        open(os.path.join(sl, "sshare_l"), "w").write(tree)
        hour_ago = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 3600))
        open(os.path.join(sl, "sacct"), "w").write(f"7|{hour_ago}|Unknown|cpu=1,billing=1\n")  # the gateway's job: an hour so far
        su, sf, st, stab = (os.path.join(sd, f) for f in ("usage.json", "facts.json", "state.json", "site_factor.txt"))
        json.dump({"t": time.time(), "usage": {"u10": 15.0}}, open(su, "w"))
        open(os.path.join(sl, "pend"), "w").write("3600")
        open(os.path.join(sl, "partition.hidp"), "w").write("PartitionName=hidp Hidden=YES AllowGroups=ALL QoS=N/A Nodes=n2\n")
        probes = {u: subprocess.run(FS + ["sbatch", "--parsable", "-A", "hpc", "-J", "probe"] + (["-p", "hidp"] if u == "u30" else [])
                                    + [os.path.join(W, "bin", "sleep.sh")],  # u30's in a hidden partition: read with squeue -a
                                    env=dict(ENV, FAKESLURM_USER=u), capture_output=True, text=True).stdout.strip() for u in ("u0", "u10", "u20", "u30")}
        hidden = subprocess.run(FS + ["sbatch", "--parsable", "-A", "hpc", "-J", "probe2", os.path.join(W, "bin", "sleep.sh")],
                                env=dict(ENV, FAKESLURM_USER="u20"), capture_output=True, text=True).stdout.strip()
        os.remove(os.path.join(sl, "pend"))
        own_job = subprocess.run(FS + ["sbatch", "--parsable", "-J", "yawn-own-m1", os.path.join(W, "bin", "sleep.sh")],
                                 env=dict(ENV, FAKESLURM_USER="u10"), capture_output=True, text=True).stdout.strip()  # runs at once
        subprocess.run(FS + ["scontrol", "update", f"JobId={probes['u0']}", "SiteFactor=123"], env=dict(ENV, FAKESLURM_PRIVILEGED="1"))  # the site's own
        subprocess.run(FS + ["scontrol", "update", f"JobId={hidden}", "SiteFactor=77"], env=dict(ENV, FAKESLURM_PRIVILEGED="1"))
        fs("scontrol", "hold", hidden)  # held: Slurm gives it no priority and sprio does not list it

        def site_of(job):  # what Slurm holds, listed or not
            return json.load(open(os.path.join(sl, f"job.{job}")))["site"]

        def settle(*a, operator=True):
            try:
                r = subprocess.run([sys.executable, os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"), *a], capture_output=True, text=True,
                                   env=dict(ENV, **({"FAKESLURM_PRIVILEGED": "1"} if operator else {})), timeout=120,
                                   preexec_fn=lambda: os.umask(0o077))  # a schedule's umask must not hide the facts from the gateway
            except subprocess.TimeoutExpired:
                return 124, "settle.py did not end"
            return r.returncode, r.stdout + r.stderr

        def sites():
            got = dict(ln.split("|") for ln in fs("sprio", "-h", "-o", "%i|%S").splitlines())
            return {u: int(got.get(j, "-999")) for u, j in probes.items()}
        run = ("run", "--stage", "write", "--usage", su, "--facts", sf, "--state", st)
        shp = os.path.join(sl, "sshare")
        shares_before = open(shp).read() if os.path.exists(shp) else None
        open(shp, "w").write("hpc|u10|0.75\nhpc|u20|0.5\n")  # what the facts read: weight 10000 x FairShare
        slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"] + "hpc|u10|normal|\nhpc|u20|normal|\n")
        open(os.path.join(sl, "partition.noyawn"), "w").write("PartitionName=noyawn AllowGroups=ALL AllowQos=normal QoS=N/A Nodes=n3\n")
        open(os.path.join(sl, "partition.denyyawn"), "w").write("PartitionName=denyyawn AllowGroups=ALL DenyQos=yawn QoS=N/A Nodes=n4\n")
        code, out = settle(*run)
        os.remove(os.path.join(sl, "partition.noyawn"))
        os.remove(os.path.join(sl, "partition.denyyawn"))
        slurm_settings()
        if shares_before is None:
            os.remove(shp)
        else:
            open(shp, "w").write(shares_before)
        written = json.load(open(sf)) if os.path.exists(sf) else {}
        facts_mode = oct(os.stat(sf).st_mode & 0o777) if os.path.exists(sf) else None
        first = sites()
        facts_ok = "gpu" in written.get("users", {}).get("alice", {}) and written.get("fsterm", {}).get("u10") == 5000 and written["fsterm"].get("u20") == 7500 \
            and facts_mode == "0o640" and written.get("own", {}).get(own_job) == ["u10", "yawn-own-m1", ""] \
            and (written.get("settled") or {}).get("why") is None and written["settled"].get("site_own") == 1 \
            and "noyawn" not in written["users"]["alice"] and "denyyawn" not in written["users"]["alice"]
        fs("scancel", own_job)
        writes = len(open(os.path.join(sl, "updates")).read().splitlines())
        code2, _ = settle(*run)
        again = len(open(os.path.join(sl, "updates")).read().splitlines()) - writes
        check("settle.py run: each waiting job gets its user's settled delta as SiteFactor (u10 used 15: -2500, u20 +2500), the site's"
              " own value stays (u0: 123, and 77 on a held job sprio does not list, read there as nothing), the facts are written"
              " with the settled use in the fair-share terms (u10: 7500 - 2500), users' own model jobs (found by name, with their comment: the mark their token is made with) and how the"
              " run went (one job with the site's own value), only for the partitions the shared QoS may run in, readable by the"
              " group under umask 077; a second run writes no job again",
              code == 0 and code2 == 0 and first == {"u0": 123, "u10": -2500, "u20": 2500, "u30": 0} and site_of(hidden) == 77
              and facts_ok and again == 0, f"{code} {first} hidden={site_of(hidden)} facts={written.get('fsterm')} {written.get('own')}"
              f" {written.get('settled')} {facts_mode} again={again} {out[-300:]}")
        fs("scancel", hidden)
        json.dump({"t": time.time() - 28 * 86400, "usage": {"u10": 30.0}}, open(su, "w"))  # written one half-life ago (28 days)
        code, out = settle(*run)
        old = json.load(open(sf)).get("settled") or {}
        check("settle.py run with a usage file the gateway wrote long ago: the use is decayed to now as Slurm decays it (30 used one"
              " half-life ago counts as 15) and settled; when it was written is in the facts",
              code == 0 and sites() == first and abs(time.time() - 28 * 86400 - (old.get("usage_t") or 0)) < 60, f"{code} {sites()} {old} {out[-300:]}")
        writes = len(open(os.path.join(sl, "updates")).read().splitlines())
        json.dump({"t": time.time(), "usage": {"u10": 30.0}}, open(su, "w"))  # (u10 used 30 now: u10 -5000, u20 +2500 as now, u30 +2500)
        sv = os.path.join(sd, "values.json")
        observe = ("run", "--usage", su, "--facts", sf, "--state", st)  # (no --stage: observe)
        code_o, out_o = settle(*observe, operator=False)  # (as an ordinary user: it writes nothing into Slurm)
        seen_o = json.load(open(sv)) if os.path.exists(sv) else {}
        stage_o = (json.load(open(sf)).get("settled") or {}).get("stage")
        code_t, out_t = settle(*observe, "--table", os.path.join(sd, "t_observe.txt"))
        check("settle.py run at its observe stage (the default): it writes nothing into Slurm (not even as an ordinary user, nor"
              " over values an earlier write stage wrote, which it says are there), writes the values it would write and how many"
              " waiting jobs each would change to values.json beside its state and to its output, and marks the facts with its stage"
              " (the gateway then sends no request to the shared models); --table is for the write stage",
              code_o == 0 and sites() == first and len(open(os.path.join(sl, "updates")).read().splitlines()) == writes
              and {(v["user"], v["site_factor"]) for v in seen_o.get("values", [])} == {("u10", -5000), ("u20", 2500), ("u30", 2500)}
              and seen_o.get("jobs_to_change") == 2 and "u10 in hpc: SiteFactor -5000" in out_o and "waiting jobs it would change: 2" in out_o
              and "settle.py reset" in out_o and stage_o == "observe" and mode("settle/values.json") == "0o600"
              and code_t == 1 and "--table is for the write stage" in out_t and not os.path.exists(os.path.join(sd, "t_observe.txt")),
              f"{code_o} {sites()} {seen_o} {stage_o} {out_o[-600:]} | {code_t} {out_t[-200:]}")
        gt = open(os.path.join(ROOT, "contrib", "slurm-settle", "real_slurm_check", "ground_truth.sh")).read()
        gt_runs = re.findall(r"^RUN=\"(run\b[^\"]*)\"", gt, re.M)
        check("the check on a test installation of Slurm (real_slurm_check/ground_truth.sh) runs the settling role at its"
              " write stage: it compares the priorities after the values are written with those after real use, and the"
              " observe stage writes none",
              len(gt_runs) == 1 and gt_runs[0].split()[1:3] == ["--stage", "write"], f"{gt_runs}")
        code, out = settle(*run, operator=False)
        check("settle.py run as an ordinary user: Slurm refuses the SiteFactor, it says so (is this user an Operator?) and exits with"
              " 1; the values written before stay as they were", code == 1 and "Operator" in out and sites() == first, f"{code} {sites()} {out[-300:]}")
        open(os.path.join(sl, "update_fails"), "w").write(probes["u10"])  # u10's job ends while the run writes (as Slurm says)
        code, out = settle(*run)  # u10 used 30 now: u10 -5000, u20 +2500, u30 +2500
        partial = sites()
        os.remove(os.path.join(sl, "update_fails"))
        code2, out2 = settle(*run)
        check("settle.py run when Slurm cannot write one job (it ended meanwhile; scontrol writes the others and exits 1): the others are"
              " written, it is not taken for an error, and the next run writes the one it could not (its value is still this role's)",
              code == 0 and partial == {"u0": 123, "u10": -2500, "u20": 2500, "u30": 2500} and code2 == 0
              and sites() == {"u0": 123, "u10": -5000, "u20": 2500, "u30": 2500}, f"{code} {partial} {code2} {sites()} {out[-200:]} {out2[-200:]}")
        os.remove(os.path.join(sl, "partition.hidp"))  # (u30's job waited in a hidden partition until here: its values above need -a)
        fs("release", probes["u20"])  # it starts (a value this role wrote), then Slurm requeues it under the same id
        t0 = time.time()
        while fs("squeue", "-h", "-j", probes["u20"], "-o", "%T") != "RUNNING" and time.time() - t0 < 10:
            time.sleep(0.3)
        settle(*run)
        fs("preempt", probes["u20"])
        t0 = time.time()
        while fs("squeue", "-h", "-j", probes["u20"], "-o", "%T") != "PENDING" and time.time() - t0 < 10:
            time.sleep(0.3)
        fs("reason", probes["u20"], "Priority")  # kept waiting
        json.dump({"t": time.time(), "usage": {"u30": 15.0}}, open(su, "w"))  # u30 used 15: nobody's rank moves
        code, out = settle(*run)
        check("settle.py run: a job that ran with this role's value and was requeued (same id) still holds this role's value, which it"
              " sets back to 0 when owed nothing (as for the others)", code == 0 and sites() == {"u0": 123, "u10": 0, "u20": 0, "u30": 0},
              f"{code} {sites()} {out[-300:]}")
        json.dump({"t": time.time(), "usage": {"u10": 15.0}}, open(su, "w"))
        guards = []
        for what, prep in (("usage through a link", lambda: (json.dump({"t": time.time(), "usage": {"u10": 15.0}}, open(su + ".real", "w")),
                                                             os.remove(su), os.symlink(su + ".real", su))),
                           ("a usage file bigger than the gateway writes", lambda: (os.remove(su), open(su, "w").write("{}"), os.truncate(su, 65 * 2 ** 20))),
                           ("more use than the gateway's jobs could have had", lambda: (os.remove(su), json.dump({"t": time.time(), "usage": {"u10": 1e7}}, open(su, "w")))),
                           ("sshare's columns renamed", lambda: open(os.path.join(sl, "sshare_l"), "w").write(tree.replace("Account|", "Acct|", 1)))):
            settle(*run)  # settled first
            prep()
            code, out = settle(*run)
            guards.append((what, code, sites(), "nothing settled" in out, (json.load(open(sf)).get("settled") or {}).get("why") or ""))
            open(os.path.join(sl, "sshare_l"), "w").write(tree)
            if os.path.islink(su) or os.path.getsize(su) > 2 ** 20:
                os.remove(su)
            json.dump({"t": time.time(), "usage": {"u10": 15.0}}, open(su, "w"))
        check("settle.py run writes nothing and sets the values it wrote back to 0 (not the site's own), with exit 1 and the reason in"
              " the facts, when the usage is reached through a link or is bigger than the gateway writes, the use exceeds what the"
              " gateway's jobs could have used (sacct), or sshare's columns are not the ones it reads",
              all(c == 1 and s_ == {"u0": 123, "u10": 0, "u20": 0, "u30": 0} and said and why for _, c, s_, said, why in guards)
              and "size" in guards[1][4], str(guards))  # (the big file is refused before it is read: for its size)
        shares_now = open(shp).read() if os.path.exists(shp) else None
        open(shp, "w").write("hpc|u10|0.75\nhpc|u20|0.5\n")
        slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"] + "hpc|u10|normal|\nhpc|u20|normal|\n")
        settle(*run)
        before = sites()
        open(os.path.join(sl, "sshare_l"), "w").write(tree.replace("|0.75", "|0.9"))  # FairShare not reproduced by either reading
        code, out = settle(*run)
        waited = (sites(), (json.load(open(sf)).get("settled") or {}).get("why") or "")
        marked = (json.load(open(sf)).get("settled") or {}).get("waiting")
        reset_w = (json.load(open(sf)).get("settled") or {}).get("reset")
        terms_waiting = {u_: json.load(open(sf))["fsterm"].get(u_) for u_ in ("u10", "u20")}
        stj = json.load(open(st))
        since_kept = isinstance(stj.get("unreproduced_since"), (int, float))
        stj["unreproduced_since"] = time.time() - 3600  # as if for an hour
        json.dump(stj, open(st, "w"))
        code2, out2 = settle(*run)
        cleared = sites()
        marked2 = (json.load(open(sf)).get("settled") or {}).get("waiting")
        reset2 = (json.load(open(sf)).get("settled") or {}).get("reset")
        check("settle.py run marks in the facts when it set the values it wrote back to 0 (reset: the gateway then sends no request"
              " to the shared models), and not while it only waits for Slurm's next priority cycle", reset2 is True and not reset_w,
              f"waiting: {reset_w}, after an hour: {reset2}")
        open(os.path.join(sl, "sshare_l"), "w").write(tree)
        code3, _ = settle(*run)
        settled_again = sites()
        open(os.path.join(sl, "sshare_l"), "w").write(tree.replace("|0.75", "|0.9"))
        code4, _ = settle(*run)  # a new spell: it waits again (the time of the last one was cleared)
        again = sites()
        open(os.path.join(sl, "sshare_l"), "w").write(tree)
        settle(*run)
        open(os.path.join(sl, "sshare_l"), "w").write(tree.replace("|0.75", "|0.9"))
        stj = json.load(open(st))
        stj["unreproduced_since"] = time.time() - 3600  # a spell begun an hour ago, and every run since stopped (slurmdbd down):
        stj["read_t"] = time.time() - 3600  # the fair-share last read then
        json.dump(stj, open(st, "w"))
        code5, _ = settle(*run)
        after_stops = (sites(), (json.load(open(sf)).get("settled") or {}).get("waiting"))
        windows = []
        for read_ago in (630, 1000):  # the last read within two of Slurm's 5-minute cycles and 60 s (660 s), and beyond
            stj = json.load(open(st))
            stj["unreproduced_since"], stj["read_t"] = time.time() - 3600, time.time() - read_ago
            json.dump(stj, open(st, "w"))
            windows.append(settle(*run)[0])
            open(os.path.join(sl, "sshare_l"), "w").write(tree)
            settle(*run)
            open(os.path.join(sl, "sshare_l"), "w").write(tree.replace("|0.75", "|0.9"))
        stj = json.load(open(st))
        stj["unreproduced_since"], stj["read_t"] = time.time() - 3600, time.time() - 1000
        json.dump(stj, open(st, "w"))
        waited_first = settle(*run)[0]  # waited out afresh, and it read the fair-share now
        stj = json.load(open(st))
        stj["unreproduced_since"] = time.time() - 3600  # (as if that spell had begun long before)
        json.dump(stj, open(st, "w"))
        waited_read = settle(*run)[0]
        stj = json.load(open(st))
        stj["unreproduced_since"], stj["read_t"] = time.time() - 3600, time.time() - 645
        json.dump(stj, open(st, "w"))
        open(os.path.join(sl, "sshare_sleep"), "w").write("20")  # (sshare -l takes 20 s)
        slow_read = settle(*run)[0]
        os.remove(os.path.join(sl, "sshare_sleep"))
        open(os.path.join(sl, "sshare_l"), "w").write(tree)
        settle(*run)
        open(os.path.join(sl, "sshare_l"), "w").write(tree.replace("|0.75", "|0.9"))
        unread = []
        for between in ("no usage file", "reset"):  # runs that read no fair-share in between, though they write the state
            stj = json.load(open(st))
            stj["unreproduced_since"], stj["read_t"] = time.time() - 3600, time.time() - 1000
            json.dump(stj, open(st, "w"))
            if between == "reset":
                settle("reset", "--state", st)
            else:
                os.rename(su, su + ".away")
                settle(*run)
                os.rename(su + ".away", su)
            unread.append(settle(*run)[0])
            open(os.path.join(sl, "sshare_l"), "w").write(tree)
            settle(*run)
            open(os.path.join(sl, "sshare_l"), "w").write(tree.replace("|0.75", "|0.9"))
        open(os.path.join(sl, "sshare_l"), "w").write(tree)
        settle(*run)
        slurm_settings()
        if shares_now is None:
            os.remove(shp)
        else:
            open(shp, "w").write(shares_now)
        check("settle.py run when Slurm's fair-share is not reproduced: at first it leaves the values as they are (Slurm may be between"
              " its priority cycles), keeps their part in the gateway's order (u10 5000, u20 7500), notes since when in its state and"
              " says so in the facts, marked as waiting (exit 0); when that lasts beyond two cycles it sets them back to 0 and exits with"
              " 1 (a version or a setting changed; not marked as waiting); reproduced again, it settles again, and a later spell is waited"
              " out afresh",
              code == 0 and waited[0] == before and "not reproduced since" in waited[1] and since_kept and terms_waiting == {"u10": 5000, "u20": 7500}
              and marked is True and code2 == 1 and "nothing settled" in out2 and cleared == {"u0": 123, "u10": 0, "u20": 0, "u30": 0}
              and not marked2 and code3 == 0 and settled_again == before and code4 == 0 and again == before,
              f"{code} {waited} {marked} {since_kept} {terms_waiting} {code2} {cleared} {marked2} {code3} {settled_again} {code4} {again} {out2[-200:]}")
        check("settle.py run after runs that stopped (the fair-share last read an hour ago, a spell begun before): it saw nothing"
              " meanwhile, so a fair-share not reproduced now is waited out afresh, the values left as they are",
              code5 == 0 and after_stops == (before, True), f"{code5} {after_stops} {before}")
        check("settle.py run: the runs before it read the fair-share 630 s ago, within the window (two of Slurm's cycles and"
              " 60 s): the spell begun an hour ago goes on, so the values go back to 0; read 1000 s ago, beyond it: waited out"
              " afresh", windows == [1, 0], str(windows))
        check("settle.py run after a run that read no fair-share (no usage file) or a reset, which write the state but saw"
              " nothing of Slurm's fair-share: the last read is still 1000 s ago, so a spell begun before is waited out afresh",
              unread == [0, 0], str(unread))
        check("settle.py run: a run that waits has read the fair-share, so the next counts from it (a spell begun long before"
              " then goes back to 0); a slow read (20 s) is not counted in (read 645 s before this run began, within 660 s)",
              (waited_first, waited_read, slow_read) == (0, 1, 1), str((waited_first, waited_read, slow_read)))
        lk = open(st + ".lock", "a")
        import fcntl
        fcntl.flock(lk, fcntl.LOCK_EX)
        code, out = settle(*run)
        fcntl.flock(lk, fcntl.LOCK_UN)
        lk.close()
        os.chmod(st + ".lock", 0o664)  # as an earlier version left it, open to the group
        settle(*run)
        lock_mode = oct(os.stat(st + ".lock").st_mode & 0o777)
        check("settle.py run while an earlier run still goes: it does nothing and waits for nobody (exit 0); its lock is its alone"
              " (0600, so the gateway's group cannot hold it and keep every run idle)", code == 0 and "still going" in out and lock_mode == "0o600",
              f"{code} {lock_mode} {out[-200:]}")
        use_now = {"t": time.time(), "usage": {"u10": 30.0}}
        json.dump(use_now, open(su, "w"))
        code, out = settle("run", "--stage", "write", "--usage", su, "--facts", os.path.join(sd, "no-such-dir", "facts.json"), "--state", st)
        kept_state = json.load(open(st))["jobs"].get(probes["u10"]) if os.path.exists(st) else None
        check("settle.py run whose facts cannot be written: the values it wrote are in its state already (written first), so they"
              " stay its own", code == 1 and site_of(probes["u10"]) == -5000 and kept_state == [-5000], f"{code} {site_of(probes['u10'])} {kept_state} {out[-200:]}")
        good_state = open(st).read()
        open(st, "w").write("{not json")  # damaged (or, for another user, unreadable)
        json.dump({"t": time.time(), "usage": {"u10": 15.0}}, open(su, "w"))
        code, out = settle(*run)
        damaged = sites()
        open(st, "w").write(good_state)
        check("settle.py run with a state it cannot read: it does nothing and says so (going on would take its own values for the"
              " site's, for good)", code == 1 and "cannot read its state" in out and damaged["u10"] == -5000, f"{code} {damaged} {out[-200:]}")
        read_t = json.load(open(sf)).get("t")
        own_new = subprocess.run(FS + ["sbatch", "--parsable", "-J", "yawn-own-m1", os.path.join(W, "bin", "sleep.sh")],
                                 env=dict(ENV, FAKESLURM_USER="u20"), capture_output=True, text=True).stdout.strip()  # runs at once
        was = json.load(open(sf))
        json.dump({**was, "settled": {**(was.get("settled") or {}), "waiting": True}}, open(sf, "w"))  # the last run waited
        open(os.path.join(sl, "sacctmgr_fails"), "w").write("")
        code, out = settle(*run)
        dbd_down = sites()
        os.remove(os.path.join(sl, "sacctmgr_fails"))
        during = json.load(open(sf))
        fs("scancel", own_new)
        check("settle.py run while slurmdbd does not answer: it stops and leaves the values as they are (Slurm still orders the jobs"
              " by them)", code == 1 and "stopped" in out and dbd_down["u10"] == -5000, f"{code} {dbd_down} {out[-200:]}")
        check("settle.py run while slurmdbd does not answer: the users' own jobs alone are read again (slurmctld) into the facts, so"
              " that one started meanwhile serves its user; the rest keeps when it was read, and says why (not as waiting, though the"
              " run before waited: --check says it is an error)",
              during.get("own", {}).get(own_new) == ["u20", "yawn-own-m1", ""] and during.get("t") == read_t
              and "did not answer" in (during.get("settled") or {}).get("why", "") and (during.get("settled") or {}).get("waiting") is False, f"{own_new} {during.get('own')} {during.get('settled')}")
        slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"] + "hpc|u10|normal|\nhpc|u20|normal|\n")  # (their default accounts)
        shares_now = open(shp).read() if os.path.exists(shp) else None
        open(shp, "w").write("hpc|u10|0.75\nhpc|u20|0.5\n")  # (their fair-share terms in the facts)
        slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"] + "hpc|u10|normal|\nhpc|u20|normal|\n",
                       scontrol_config=GOOD["scontrol_config"].replace("PriorityFlags = \n", "PriorityFlags = INCR_ONLY\n"))
        code, out = settle(*run)
        incr = sites()
        slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"] + "hpc|u10|normal|\nhpc|u20|normal|\n")
        check("settle.py run where PriorityFlags has INCR_ONLY: it stops and sets the values it wrote back to 0 (Slurm then never"
              " lowers a waiting job's priority for its user's own use, while a SiteFactor lowers it at once)",
              code == 1 and "INCR_ONLY" in out and incr["u10"] == 0, f"{code} {incr} {out[-200:]}")
        settle(*run)
        before, facts_before, added_before = sites(), json.load(open(sf)), json.load(open(st)).get("fsterm_added") or {}
        open(os.path.join(sl, "refuses"), "w").write("sacctmgr")
        code, out = settle(*run)
        refused, facts_after = sites(), json.load(open(sf))
        os.remove(os.path.join(sl, "refuses"))
        terms = {u_: facts_before["fsterm"][u_] - added_before.get(u_, 0) for u_ in facts_before["fsterm"]}
        moved = {u_ for u_ in terms if terms[u_] != facts_before["fsterm"][u_]}
        check("settle.py run when sacctmgr refuses a field (a version that renamed it): what Slurm prints is not read, so it sets"
              " the values back to 0 and says why (exit 1); the facts it read before stay, with this run's reason and without what"
              " the values added to the gateway's order, and with the time they were read", code == 1 and "nothing settled" in out
              and refused == {"u0": 123, "u10": 0, "u20": 0, "u30": 0} and moved == {"u10", "u20"}
              and "sacctmgr: Unknown field" in ((facts_after.get("settled") or {}).get("why") or "") and facts_after["fsterm"] == terms
              and facts_after["t"] == facts_before["t"], f"{code} {refused} {added_before} {facts_before['fsterm']} {facts_after['fsterm']} {facts_after.get('settled')} {out[-200:]}")
        settle(*run)
        again = sites()
        open(os.path.join(sl, "refuses"), "w").write("sshare")
        code_s, out_s = settle(*run)
        refused_s = sites()
        os.remove(os.path.join(sl, "refuses"))
        settle(*run)
        open(os.path.join(sl, "sacct_fails"), "w").write("")
        code_l, out_l = settle(*run)
        later = sites()
        os.remove(os.path.join(sl, "sacct_fails"))
        stall = ("import subprocess, sys; sys.path.insert(0, sys.argv[1]); import runpy, yawn_slurm.facts as f; real = f._run\n"
                 "def run(a, t=60, env=None):\n    if 'flags=assoc' in a: raise subprocess.TimeoutExpired(a, t)\n    return real(a, t, env)\n"
                 "f._run = run; sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')")
        r_t = subprocess.run([sys.executable, "-c", stall, ROOT, os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"), *run],
                             capture_output=True, text=True, env=dict(ENV, FAKESLURM_PRIVILEGED="1"), timeout=120)
        stalled = sites()
        check("settle.py run when sshare refuses a field: not read, so the values go back to 0 with the reason, the command named"
              " (exit 1); when a command after the facts gets no answer (sacct: slurmdbd down) or none in time (slurmctld's"
              " records), it stops and leaves the values as they are, as when the facts get none (Slurm still orders by them)",
              code_s == 1 and "nothing settled" in out_s and "sshare: error: Invalid field requested" in out_s
              and refused_s == {"u0": 123, "u10": 0, "u20": 0, "u30": 0} and code_l == 1 and "stopped" in out_l and later == before
              and "sacct: error: Problem talking" in out_l and "sacct: sacct" not in out_l
              and r_t.returncode == 1 and "stopped" in r_t.stderr and "Traceback" not in r_t.stderr and stalled == before,
              f"{code_s} {refused_s} {out_s[-150:]} | {code_l} {later} {out_l[-150:]} | {r_t.returncode} {stalled} {r_t.stderr[-300:]}")
        slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"] + "hpc|u10|normal|\nhpc|u20|normal|\n")
        settle(*run)
        written_b = sites()
        bound = ("import importlib.util, sys\nspec = importlib.util.spec_from_file_location('settle', sys.argv[1])\n"
                 "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                 "m.table = lambda root, ledger, weight, default=None: {('u10', 'hpc'): int(weight) + 1, ('u20', 'hpc'): 7}\n"
                 "sys.argv = sys.argv[1:]; m.main()")  # (what a wrong computation would give: beyond the weight)
        r_b = subprocess.run([sys.executable, "-c", bound, os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"), *run],
                             capture_output=True, text=True, env=dict(ENV, FAKESLURM_PRIVILEGED="1"), timeout=120)
        bounded, settled_b = sites(), json.load(open(sf)).get("settled") or {}
        why_b = settled_b.get("why") or ""
        check("settle.py run that would write a SiteFactor larger than PriorityWeightFairshare (no change in fair-share can"
              " move a priority more) writes none, sets the values it wrote back to 0, marks that for the gateway, and says why"
              " (exit 1): who and how much in its own output alone, not in the reason the facts show every user",
              written_b != bounded and bounded == {"u0": 123, "u10": 0, "u20": 0, "u30": 0} and r_b.returncode == 1
              and "larger than PriorityWeightFairshare (10000)" in why_b and not any(w in why_b for w in ("u10", "hpc", "10001"))
              and "u10 in hpc would be 10001" in r_b.stderr and settled_b.get("reset") is True and "Traceback" not in r_b.stderr,
              f"{written_b} {bounded} {settled_b} {r_b.returncode} {r_b.stderr[-300:]}")
        slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"] + "hpc|u10|normal|\nhpc|u20|normal|\n",
                       sacctmgr_qos=GOOD["sacctmgr_qos"].replace("|1.000000|", "|1,0|", 1))
        code, out = settle(*run)
        unread = sites()
        slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"] + "hpc|u10|normal|\nhpc|u20|normal|\n")
        settle(*run)
        settled_again = sites()
        slurm_settings()
        if shares_now is None:
            os.remove(shp)
        else:
            open(shp, "w").write(shares_now)
        check("settle.py run when sacctmgr prints a number it cannot read: it sets the values back to 0 and says why (exit 1, no"
              " traceback); the next run settles again", again == before and code == 1 and "nothing settled" in out and "Traceback" not in out
              and unread == {"u0": 123, "u10": 0, "u20": 0, "u30": 0} and settled_again == before, f"{again} {code} {unread} {settled_again} {out[-300:]}")
        fs("scontrol", "hold", probes["u20"])
        json.dump({"t": time.time(), "usage": {"u30": 15.0}}, open(su, "w"))
        settle(*run)
        kept = site_of(probes["u20"])
        known = len(json.load(open(st))["jobs"])
        code, out = settle("reset", "--state", st)
        fs("scontrol", "release", probes["u20"])
        check("settle.py run leaves a held job's value as it is (u20: 2500, though now owed less); reset sets the values it wrote back"
              " to 0, held or not, the site's own stays, and says how many jobs it knew", kept == 2500 and code == 0
              and sites() == {"u0": 123, "u10": 0, "u20": 0, "u30": 0} and known > 0 and f"it knew {known} job(s)" in out,
              f"kept={kept} {code} {sites()} {known} {out}")
        for j in probes.values():
            fs("scancel", j)

        # ---- the use the settling role allows: what the gateway's jobs could have used, decayed, times the highest UsageFactor ----
        st2 = os.path.join(sd, "state2.json")
        run2 = ("run", "--stage", "write", "--usage", su, "--facts", sf, "--state", st2)
        ended = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 28 * 86400))
        began = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 28 * 86400 - 3600))
        open(os.path.join(sl, "sacct"), "w").write(f"8|{began}|{ended}|cpu=1,billing=1\n")  # an hour, ended one half-life ago: 1800 now
        caps = []
        for use, extra in ((2000.0, False), (1700.0, False), (3000.0, True), (4000.0, True)):
            if extra:  # a user whose lowest QoS counts use twice: the gateway books twice the time for them
                slurm_settings(sacctmgr_qos=GOOD["sacctmgr_qos"] + "dbl|00:00:00|yawn|cluster|2.000000||5\n",
                               sacctmgr_assoc=GOOD["sacctmgr_assoc"] + "hpc|ula|dbl|\n")
            json.dump({"t": time.time(), "usage": {"u10": use}}, open(su, "w"))
            caps.append(settle(*run2)[0])
            slurm_settings()
        check("settle.py run: the use it allows is the gateway's jobs' billing times their run, decayed as Slurm decays usage (an hour"
              " that ended one half-life ago: 1800; 2000 is refused, 1700 is not), times the highest UsageFactor of a user's lowest QoS"
              " (2: 3000 allowed, 4000 not)", caps == [1, 0, 0, 1], str(caps))
        slurm_settings(scontrol_config=GOOD["scontrol_config"].replace("PriorityDecayHalfLife = 28-00:00:00", "PriorityDecayHalfLife = 00:00:00"))
        json.dump({"t": time.time(), "usage": {"u10": 15.0}}, open(su, "w"))
        code0, _ = settle(*run2)
        why0 = (json.load(open(sf)).get("settled") or {}).get("why") or ""
        slurm_settings()
        check("settle.py run with a half-life of 0 (usage that does not decay): it does not settle and says why (the use it could"
              " allow would have no bound in time)", code0 == 1 and "PriorityDecayHalfLife is 0" in why0, f"{code0} {why0!r}")
        os.remove(os.path.join(sl, "sacct"))
        open(os.path.join(sl, "sacct"), "w").write(f"7|{hour_ago}|Unknown|cpu=1,billing=1\n")

        # ---- a user with two associations; the values for job_submit.lua (--table) ----
        st3 = os.path.join(sd, "state3.json")
        open(os.path.join(sl, "sshare_l"), "w").write(sshare_text([
            (0, "root", "", 0, 130.0), (1, "hpc", "", 1, 60.0), (2, "hpc", "u0", 1, 0.0), (2, "hpc", ME, 1, 10.0),
            (2, "hpc", "u20", 1, 20.0), (2, "hpc", "u30", 1, 30.0), (1, "lab2", "", 1, 70.0), (2, "lab2", "u20", 1, 70.0)]))
        open(shp, "w").write("hpc|u20|0.6\nlab2|u20|0.2\n")  # what the facts read
        slurm_settings(sacctmgr_assoc=GOOD["sacctmgr_assoc"] + "hpc|u20|normal|\nlab2|u20|normal|\n")  # u20's default: hpc (the first)
        open(os.path.join(sl, "pend"), "w").write("3600")
        two_jobs = {a: subprocess.run(FS + ["sbatch", "--parsable", "-A", a, "-J", "probe", os.path.join(W, "bin", "sleep.sh")],
                                      env=dict(ENV, FAKESLURM_USER="u20"), capture_output=True, text=True).stdout.strip() for a in ("hpc", "lab2")}
        os.remove(os.path.join(sl, "pend"))
        json.dump({"t": time.time(), "usage": {ME: 15.0}}, open(su, "w"))  # hpc falls behind lab2: u20's lab2 association moves up
        code, out = settle("run", "--stage", "write", "--usage", su, "--facts", sf, "--state", st3, "--table", stab)
        got = dict(ln.split("|") for ln in fs("sprio", "-h", "-o", "%i|%S").splitlines())
        written = json.load(open(sf))
        lines = open(stab).read().splitlines() if os.path.exists(stab) else []
        slurm_settings()
        if shares_before is None:
            os.remove(shp)
        else:
            open(shp, "w").write(shares_before)
        open(os.path.join(sl, "sshare_l"), "w").write(tree)
        for j in two_jobs.values():
            fs("scancel", j)
        uid = str(os.getuid())
        check("settle.py run: each association of a user gets its own delta (u20 in lab2: +8000, in hpc: 0); the gateway's order for"
              " u20 adds only the default account's (6000 stays); --table writes the values for job_submit.lua by uid (this user,"
              " who used 15: -4000)",
              code == 0 and got.get(two_jobs["lab2"]) == "8000" and got.get(two_jobs["hpc"]) == "0" and written["fsterm"].get("u20") == 6000
              and f"{uid} hpc -4000" in lines, f"{code} {got} fsterm={written['fsterm'].get('u20')} {lines} {out[-300:]}")
        # ---- settle.py check; slurmctld's records and associations for one partition, through a run; a table it cannot write ----
        rc = subprocess.run([sys.executable, os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"), "check"], capture_output=True,
                            text=True, env=dict(ENV, FAKESLURM_PRIVILEGED="1"))
        open(os.path.join(sl, "sshare_l"), "w").write(tree.replace("|0.75", "|0.9"))
        rc2 = subprocess.run([sys.executable, os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"), "check"], capture_output=True,
                             text=True, env=dict(ENV, FAKESLURM_PRIVILEGED="1"))
        open(os.path.join(sl, "sshare_l"), "w").write(tree)
        check("settle.py check asks Slurm itself and reads as a run does: MATCH (exit 0), or NO MATCH (exit 1)",
              rc.returncode == 0 and "MATCH:" in rc.stdout and rc2.returncode == 1 and "NO MATCH" in rc2.stdout, rc.stdout + rc2.stdout)
        st6 = os.path.join(sd, "state6.json")
        run6 = ("run", "--stage", "write", "--usage", su, "--facts", sf, "--state", st6)
        rows6 = [(0, "root", "", 0, 1000.0), (1, "hpc", "", 1, 1000.0), (2, "hpc", "u10", 1, 100.30), (2, "hpc", "u20", 1, 100.31),
                 (2, "hpc", "u30", 9998, 799.39)]
        open(os.path.join(sl, "sshare_l"), "w").write(sshare_text(rows6))
        json.dump({"t": time.time(), "usage": {"u30": 1.0}}, open(su, "w"))
        settle(*run6)
        without = (json.load(open(sf)).get("settled") or {}).get("why") or ""
        open(os.path.join(sl, "assoc_mgr"), "w").write(mgr_text(rows6))
        settle(*run6)
        with_records = (json.load(open(sf)).get("settled") or {}).get("why")
        rc3 = subprocess.run([sys.executable, os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"), "check"], capture_output=True,
                             text=True, env=dict(ENV, FAKESLURM_PRIVILEGED="1"))
        open(os.path.join(sl, "assoc_mgr"), "w").write("")  # a layout it does not read (after an upgrade): no records
        code_l, _ = settle(*run6)
        why_l = (json.load(open(sf)).get("settled") or {}).get("why") or ""
        rc_l = subprocess.run([sys.executable, os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"), "check"], capture_output=True,
                              text=True, env=dict(ENV, FAKESLURM_PRIVILEGED="1"))
        os.remove(os.path.join(sl, "assoc_mgr"))
        check("settle.py run reads slurmctld's records (two decimals): with only whole numbers u10 and u20 look the same and Slurm's"
              " fair-share is not reproduced; with the records it is, and settle.py check says so too (and how many records it read)",
              "not reproduced" in without and with_records is None and rc3.returncode == 0 and "slurmctld's records: 5" in rc3.stdout,
              f"{without!r} {with_records!r} {rc3.stdout}")
        check("settle.py run when slurmctld's records cannot be read (their layout changed): it stops and says so, and so does"
              " settle.py check (exit 1, no traceback)", code_l == 1 and "no association records" in why_l and rc_l.returncode == 1
              and "no association records" in rc_l.stderr and "Traceback" not in rc_l.stderr, f"{code_l} {why_l!r} {rc_l.stdout} {rc_l.stderr[-300:]}")
        open(os.path.join(sl, "assoc_mgr_users"), "w").write("Current Association Manager state\n\nUser Records\n\nUserName=u10(1) DefAcct=hpc AdminLevel=None\n")
        code_u, out_u = settle(*run6)
        os.remove(os.path.join(sl, "assoc_mgr_users"))
        check("settle.py run when slurmctld's user records cannot be read (their layout changed): it stops, sets back what it wrote"
              " and says why, as for any reading it cannot make (no traceback)", code_u == 1 and "flags=users" in out_u
              and "set back to 0" in out_u and "Traceback" not in out_u, f"{code_u} {out_u[-300:]}")
        open(os.path.join(sl, "assoc_mgr_users"), "w").write("")  # (a flag scontrol does not know: nothing, and exit 0)
        code_e, out_e = settle(*run6)
        os.remove(os.path.join(sl, "assoc_mgr_users"))
        check("settle.py run when slurmctld's user records print as nothing (scontrol answers a flag it does not know with nothing,"
              " and exit 0: info_assoc_mgr.c): not read either, so it sets back what it wrote and says why",
              code_e == 1 and "flags=users" in out_e and "set back to 0" in out_e, f"{code_e} {out_e[-300:]}")
        rc_b = subprocess.run([sys.executable, os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"), "bogus"], capture_output=True, text=True)
        check("settle.py with a command it does not know says so and exits with an error (a mistyped crontab line is not silent)",
              rc_b.returncode != 0 and "no command 'bogus'" in rc_b.stderr, f"{rc_b.returncode} {rc_b.stderr[:200]}")
        rc_a = [subprocess.run([sys.executable, os.path.join(ROOT, "contrib", "slurm-settle", "settle.py")] + a, capture_output=True, text=True)
                for a in (["run", "--state", st], ["run", "--facts", st + ".facts", "--state", st], ["reset", "--state"])]
        check("settle.py run or reset missing an argument (or its value) says what it needs (no traceback)",
              all(r.returncode != 0 and "needs" in r.stderr and "Traceback" not in r.stderr for r in rc_a), str([r.stderr[:120] for r in rc_a]))
        link = os.path.join(tempfile.mkdtemp(prefix="yawn-link-"), "a", "b", "settle.py")  # (outside the tree, as deep as in it)
        os.makedirs(os.path.dirname(link))
        os.symlink(os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"), link)
        rc_k = subprocess.run([sys.executable, link], capture_output=True, text=True, cwd="/",
                              env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
        check("settle.py called through a link finds the code it reads beside the real file (says how it is used, no traceback)",
              rc_k.returncode != 0 and "settle.py run" in rc_k.stderr and "Traceback" not in rc_k.stderr, rc_k.stderr[-300:])
        open(os.path.join(sl, "sshare_l"), "w").write(sshare_text(rows6) + "  hpc|u30|9998|0.999800|799|0.333333|1.000000|\n")
        rc_d = subprocess.run([sys.executable, os.path.join(ROOT, "contrib", "slurm-settle", "settle.py"), "check"], capture_output=True,
                              text=True, env=dict(ENV, FAKESLURM_PRIVILEGED="1"))
        check("settle.py check when sshare shows an association twice (a Partition column missing or renamed): it says it cannot read"
              " it (exit 1, no traceback)", rc_d.returncode == 1 and "twice" in rc_d.stderr and "Traceback" not in rc_d.stderr,
              f"{rc_d.returncode} {rc_d.stdout} {rc_d.stderr[-300:]}")
        open(os.path.join(sl, "sshare_l"), "w").write(sshare_text(prow))
        p_jobs = {}
        for key, part in (("plain", ""), ("p2", "p2")):
            open(os.path.join(sl, "pend"), "w").write("3600")
            p_jobs[key] = subprocess.run(FS + ["sbatch", "--parsable", "-A", "hpc", "-J", "probe", *(["-p", part] if part else []),
                                               os.path.join(W, "bin", "sleep.sh")], env=dict(ENV, FAKESLURM_USER="alice"),
                                         capture_output=True, text=True).stdout.strip()
            os.remove(os.path.join(sl, "pend"))
        json.dump({"t": time.time(), "usage": {"alice": 400.0}}, open(su, "w"))
        shares_now = open(shp).read() if os.path.exists(shp) else None
        open(shp, "w").write("hpc|alice|1.0\nhpc|alice|0.666667|p2\nhpc|bob|0.333333\n")  # sshare lists the p2 row right after the plain one
        code, out = settle("run", "--stage", "write", "--usage", su, "--facts", sf, "--state", os.path.join(sd, "state7.json"), "--table", os.path.join(sd, "table7.txt"))
        got = {k: site_of(j) for k, j in p_jobs.items()}
        terms = {u_: json.load(open(sf))["fsterm"].get(u_) for u_ in ("alice", "bob")}
        if shares_now is None:
            os.remove(shp)
        else:
            open(shp, "w").write(shares_now)
        check("settle.py run: a job in a partition its user has an association for alone gets that association's value (alice in p2:"
              " +3333), her other jobs her plain association's (-6667); the gateway's order uses her plain association with its value"
              " (10000 - 6667), not the p2 row; the table for job_submit.lua holds plain associations only",
              code == 0 and got == {"plain": -6667, "p2": 3333} and abs(terms["alice"] - 3333) < 1 and abs(terms["bob"] - 6666.67) < 1,
              f"{code} {got} {terms} {out[-200:]}")
        for j in p_jobs.values():
            fs("scancel", j)
        open(os.path.join(sl, "sshare_l"), "w").write(tree)
        st8 = os.path.join(sd, "state8.json")
        json.dump({"t": time.time(), "usage": {"u10": 15.0}}, open(su, "w"))
        settle("run", "--stage", "write", "--usage", su, "--facts", sf, "--state", st8, "--table", os.path.join(sd, "table8.txt"))
        tables_before = json.load(open(st8))["tables"]
        json.dump({"t": time.time(), "usage": {"u10": 30.0}}, open(su, "w"))
        code, out = settle("run", "--stage", "write", "--usage", su, "--facts", sf, "--state", st8, "--table", os.path.join(sd, "no-such-dir", "t.txt"))
        tables_after = json.load(open(st8))["tables"]
        check("settle.py run whose table cannot be written: that run's table is not counted as this role's own (job_submit.lua does not"
              " give its values)", code == 1 and tables_after == tables_before, f"{code} {tables_before} {tables_after} {out[-200:]}")

        # ---- with job_submit.lua: the value it gave a job is this role's own from the first time a run sees the job ----
        st4, stab4 = os.path.join(sd, "state4.json"), os.path.join(sd, "table4.txt")
        run4 = ("run", "--stage", "write", "--usage", su, "--facts", sf, "--state", st4, "--table", stab4)
        open(os.path.join(sl, "sshare_l"), "w").write(tree.replace("|u10|", f"|{ME}|"))  # this user (in passwd) in u10's place
        uid = str(os.getuid())

        def submit(user, value=None, hold=False, acct="hpc"):
            open(os.path.join(sl, "pend"), "w").write("3600")
            j = subprocess.run(FS + ["sbatch", "--parsable", "-A", acct, "-J", "probe", os.path.join(W, "bin", "sleep.sh")],
                               env=dict(ENV, FAKESLURM_USER=user), capture_output=True, text=True).stdout.strip()
            os.remove(os.path.join(sl, "pend"))
            if value is not None:  # what job_submit.lua (or the site) gave it when it was submitted
                subprocess.run(FS + ["scontrol", "update", f"JobId={j}", f"SiteFactor={value}"], env=dict(ENV, FAKESLURM_PRIVILEGED="1"))
            if hold:
                fs("scontrol", "hold", j)
            return j

        def use(who, n):
            json.dump({"t": time.time(), "usage": {who: n}}, open(su, "w"))
        use(ME, 15.0)
        settle(*run4)  # table 1: ME -2500, u20 +2500
        table1 = open(stab4).read()
        held = submit("u20", 2500, hold=True)  # submitted with table 1's value, then held: no run can read it
        moved = submit("u20", 2500, acct="lab2")  # given its value in hpc, then moved by its owner to lab2 before a run
        site_first = submit("u20", 777)  # the site's own value, as a run first sees it
        site_later = submit("u20", hold=True)  # first seen while held (a table could have given it 2500), the site's 777 later
        use("u30", 15.0)  # nobody's rank moves: the tables after this give nobody anything
        for _ in range(3):
            settle(*run4)
        moved_now = site_of(moved)
        fs("scontrol", "release", held)
        subprocess.run(FS + ["scontrol", "update", f"JobId={site_later}", "SiteFactor=777"], env=dict(ENV, FAKESLURM_PRIVILEGED="1"))
        fs("scontrol", "release", site_later)
        code, out = settle(*run4)
        released = site_of(held)
        use(ME, 15.0)
        settle(*run4)  # table: ME -2500, u20 +2500
        use(ME, 30.0)
        settle(*run4)  # table: ME -5000, u20 +2500, u30 +2500
        late = submit(ME, -2500)  # given the table before the last one (the script reads it every 10 s)
        settle(*run4)
        late_now = site_of(late)
        fresh = submit(ME, -5000)  # given the last table's value; no run sees it before reset
        fs("release", held)  # it starts with this role's value (2500 again)
        fs("release", site_first)  # and these with the site's 777
        fs("release", site_later)
        t0 = time.time()
        while {fs("squeue", "-h", "-j", j, "-o", "%T") for j in (held, site_first, site_later)} != {"RUNNING"} and time.time() - t0 < 10:
            time.sleep(0.3)
        running_before = site_of(held)
        table_before = open(stab4).read()
        code_r, out_r = settle("reset", "--state", st4, "--table", stab4)
        check("with job_submit.lua: a job held across tables keeps the value the script gave it as this role's (2500, set back to 0"
              " once released and owed nothing), so does one its owner moved to another account (0 in lab2); a job given the value"
              " of the table before the last one is taken as its own too (-2500, rewritten to -5000); reset --table empties the"
              " table (it held this user's line) and sets the values back, also on a running job and on one no run saw; a job"
              " first seen with the site's own value keeps it, also through reset while it runs (777)",
              f"{uid} hpc -2500" in table1 and code == 0 and released == 0 and moved_now == 0 and late_now == -5000
              and running_before == 2500 and f"{uid} hpc -5000" in table_before and code_r == 0 and site_of(held) == 0
              and site_of(late) == 0 and site_of(fresh) == 0 and site_of(site_first) == 777 and site_of(site_later) == 777
              and open(stab4).read() == "",
              f"{code} released={released} moved={moved_now} late={late_now} running={running_before} after reset: {site_of(held)}"
              f" {site_of(late)} {site_of(fresh)} site={site_of(site_first)} table={open(stab4).read()!r} {out[-200:]} {out_r[-200:]}")
        for j in (held, moved, site_first, site_later, late, fresh):
            fs("scancel", j)
        st5 = os.path.join(sd, "state5.json")
        run5 = ("run", "--stage", "write", "--usage", su, "--facts", sf, "--state", st5, "--table", stab4)
        use(ME, 15.0)
        settle(*run5)  # the tables give u30 nothing
        u30_site = submit("u30", 2500)  # the site's own 2500, first seen while no table gives u30 anything
        settle(*run5)
        use(ME, 30.0)
        settle(*run5)  # now the tables give u30 +2500
        settle(*run5)
        use(ME, 15.0)
        settle(*run5)  # and nothing again
        check("with job_submit.lua: a job first seen with a value no table gave its user stays the site's, also once the tables give"
              " that user the same value (u30: 2500 stays when u30 is owed nothing)", site_of(u30_site) == 2500, str(site_of(u30_site)))
        fs("scancel", u30_site)
        open(os.path.join(sl, "sshare_l"), "w").write(tree)
        os.remove(os.path.join(sl, "sacct"))

        sys.path.insert(0, ROOT)
        from unittest import mock
        from yawn_slurm import gateway as gwmod

        # ---- who may use a model, and the order between users, as Slurm would decide them (read in this process) ----
        here, saved = os.getcwd(), {k: os.environ.get(k) for k in ("PATH", "FAKESLURM_DIR")}
        os.environ.update(PATH=ENV["PATH"], FAKESLURM_DIR=ENV["FAKESLURM_DIR"])
        os.makedirs(os.path.join(W, "inproc"), exist_ok=True)
        os.chdir(os.path.join(W, "inproc"))
        opened = mock.patch.object(gwmod.Gateway, "closed_why", new=None)  # (as with a settling role at its write stage: the
        opened.start()  # closing is tested on its own below)
        try:
            with mock.patch.object(gwmod, "log"):
                g = gwmod.Gateway({"listen": "127.0.0.1:1", "key_socket": SOCK, "models": {"m1": {"sbatch": SB}, "zz": {"sbatch": SB},
                                                                                         "g2": {"sbatch": GPU2}}})
                g.place = ("QoS", "yawn")  # (as check_standby finds it: tested on its own)
                try:
                    g.eligible("alice", g.models["m1"])
                    unknown = "answered"
                except OSError as e:
                    unknown = str(e)
                check("before the facts are read, whether a user may use a model is unknown (OSError: a 503, not a refusal)",
                      "not known yet" in unknown, unknown)
                zt = g.models["zz"]
                zt.job = {"id": "501", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A", "mark": "ab12"}
                got = (g.shared_job(zt, "501", g.shared_token("zz", "ab12")) is zt, g.shared_job(zt, "501", g.shared_token("zz")),
                       g.shared_job(zt, "501", g.shared_token("zz", "cd34")), g.shared_job(zt, "502", g.shared_token("zz", "ab12")))
                zt.job["mark"] = ""
                old_job = g.shared_job(zt, "501", g.shared_token("zz")) is zt
                zt.submitted, zt.job = {"job": "503", "mark": "ef56", "t": 0.0}, None  # submitted, not in squeue yet
                fresh = g.shared_job(zt, "503", g.shared_token("zz", "ef56")) is zt
                zt.submitted = None
                check("a shared job's token is its own (from its mark), checked against the job it names; a job from before marks keeps"
                      " the model's token; a job just submitted is known by the mark it was given",
                      got == (True, False, False, None) and old_job and fresh, f"{got} {old_job} {fresh}")
                g.update_facts(True)
                names = ("alice", "kate", "lena", "ravi", "pete", "uma", "vic", "bea", "cal", "olga", "pat", "hank", "iris", "gus", "hal",
                         "dan", "fay")
                el = {u: g.eligible(u, g.models["m1"]) for u in names}
                check("who may use a model is who could run their job there without --account: not without this cluster's association of"
                      " their default account, nor for another partition only, nor with MaxJobs, MaxSubmit, GrpJobs or GrpSubmit 0, nor"
                      " in a QoS without GPUs (GrpTRES gres/gpu=0), nor under an account with GrpJobs 0",
                      [el[u] for u in ("olga", "pat", "hank", "iris", "gus", "hal", "dan", "fay")] == [None] * 8
                      and None not in (el["alice"], el["kate"], el["lena"]), str(el))
                check("the default account and the association are this cluster's, though another cluster lists the user first"
                      " (pete: normal here, low there; uma: hpc here, labx there)",
                      (el["pete"] or {}).get("qos") == "normal" and (el["uma"] or {}).get("qos") == "normal", f"{el['pete']} {el['uma']}")
                check("a limit of the QoS decides before the association's (bea: MaxJobs 0, but her QoS allows 10 a user: served);"
                      " a QoS whose jobs cannot run is not the lowest (cal: not lowz, MaxJobsPU 0)",
                      (el["bea"] or {}).get("qos") == "free" and (el["cal"] or {}).get("qos") == "free", f"{el['bea']} {el['cal']}")
                check("the use is the default account's job, not the first association's (vic: hpc2 in normal, not hpc in low)",
                      (el["vic"] or {}).get("qos") == "normal", str(el["vic"]))
                sub = (g.eligible("wes", g.models["m1"]), g.eligible("xena", g.models["g2"]), g.eligible("puma", g.models["m1"]),
                       g.eligible("ulla", g.models["m1"]))
                check("a partition's AllowAccounts and DenyAccounts take the accounts below them too (wes, in labA below hpc, may use gpu;"
                      " ulla, in labB below labA, too; xena, in labxsub below labx, may not use gpu2); a QoS with no GPUs a user"
                      " (MaxTRESPU) is no choice (puma)", sub[0] is not None and sub[3] is not None and sub[1] is None and sub[2] is None, str(sub))
                import grp as grpmod
                slurm_settings(**{"partition.gpu": GOOD["partition.gpu"].replace("AllowGroups=ALL", f"AllowGroups={grpmod.getgrgid(os.getgid()).gr_name}")})
                slurm_settings(**{"partition.gpu": GOOD["partition.gpu"].replace("AllowGroups=ALL", f"AllowGroups={grpmod.getgrgid(os.getgid()).gr_name}"),
                                  "partition.gpu2": GOOD["partition.gpu2"].replace("AllowGroups=ALL", "AllowGroups=nosuchgroup"),
                                  "sacctmgr_assoc": GOOD["sacctmgr_assoc"] + "hpc|zz-not-in-passwd|normal|\n"})
                in_group = gwmod.factsmod.collect(g.slurm_conf(again=True), ["gpu", "gpu2"], lambda n: False)["users"]
                slurm_settings(**{"partition.gpu": GOOD["partition.gpu"].replace("AllowGroups=ALL", f"AllowGroups=no such group,{grpmod.getgrgid(os.getgid()).gr_name}")})
                spaced = gwmod.factsmod.collect(g.slurm_conf(again=True), ["gpu"], lambda n: False)["users"]
                SG = lambda n, gid, mem: grpmod.struct_group((n, "x", gid, mem))  # (a group database where names and gids are not one to one)
                SP = lambda n, uid, gid: pwd.struct_passwd((n, "x", uid, gid, "", "/", "/bin/sh"))
                gdb = [SG("lab1", 40001, ["bob"]), SG("lab2", 40001, ["alice"]), SG("alicealias", 30033, []), SG("alice", 30033, []),
                       SG("labdup", 40030, ["alice"]), SG("labdup", 40031, ["bob"]), SG("labgrp", 40040, ["carol"]), SG("solo", 40050, []),
                       SG("rootonly", 40060, ["root"]), SG("labnum", 40070, ["30034"]), SG("labodd", 40090, ["\u00b2", "\u0663", "1" * 5000, "alice"])]
                unlisted = [SG("ldaplab", 40080, ["alice"])]  # (found by name, not listed: a directory not enumerated)
                pdb = [SP("root", 0, 0), SP("alice", 30033, 30033), SP("bob", 30034, 30034), SP("carol", 30035, 99999)]
                hidden = [SP("erin", 30036, 40050), SP("fred", 30037, 40040), SP("gus", 30038, 40060)]

                def first(rows, ok):
                    for r in rows:
                        if ok(r):
                            return r
                    raise KeyError("none")
                lookups = dict(getgrnam=lambda n: first(gdb + unlisted, lambda r: r.gr_name == n),
                               getgrgid=lambda i: first(gdb + unlisted, lambda r: r.gr_gid == i), getgrall=lambda: list(gdb))
                plookups = dict(getpwnam=lambda n: first(pdb + hidden, lambda r: r.pw_name == n),
                                getpwuid=lambda i: first(pdb + hidden, lambda r: r.pw_uid == i), getpwall=lambda: list(pdb))
                let_in = {}
                with mock.patch.multiple(grpmod, **lookups), mock.patch.multiple(pwd, **plookups):
                    for allow in ("lab2", "alice", "labdup", "labgrp", "ALICE", "solo", "rootonly", "labnum", "ldaplab", "labodd"):
                        names = {allow}
                        members = gwmod.factsmod.group_members(names)
                        let_in[allow] = sorted(u for u in ("alice", "bob", "carol", "erin", "fred", "gus")
                                               if gwmod.factsmod.in_groups(u, names, members))
                    slurm_settings(**{"partition.gpu": GOOD["partition.gpu"].replace("AllowGroups=ALL", "AllowGroups=lab1 ")})
                    trailing = gwmod.factsmod.collect(g.slurm_conf(again=True), ["gpu"], lambda n: False)["users"]  # Slurm looks up 'lab1 '
                    slurm_settings(**{"partition.gpu": GOOD["partition.gpu"].replace("AllowGroups=ALL", "AllowGroups=lab1")})
                    gwmod.factsmod.collect(g.slurm_conf(again=True), ["gpu"], lambda n: False)
                    real_pw = pwd.getpwnam
                    with mock.patch.object(pwd, "getpwnam", side_effect=lambda n: (_ for _ in ()).throw(KeyError(n)) if n == "bob" else real_pw(n)):
                        later = gwmod.factsmod.collect(g.slurm_conf(), ["gpu"], lambda n: False)["users"]  # bob no longer found by name
                    for name in ("gpu", "gpu2", "gpux"):
                        slurm_settings(**{f"partition.{name}": GOOD[f"partition.{name}"].replace("AllowGroups=ALL", "AllowGroups=lab2")})
                    asked = []
                    with mock.patch.object(pwd, "getpwnam", side_effect=lambda n: asked.append(n) or real_pw(n)):
                        gwmod.factsmod.collect(g.slurm_conf(again=True), ["gpu", "gpu2", "gpux"], lambda n: False)
                    slurm_settings()
                slurm_settings(**{"partition.gpu2": GOOD["partition.gpu2"].replace("PartitionName=gpu2 ", "PartitionName=gpu2 Default=YES ")})
                unnamed = gwmod.factsmod.collect(g.slurm_conf(again=True), [""], lambda n: False)["users"]
                slurm_settings(**{"partition.gpu": GOOD["partition.gpu"].replace("AllowAccounts=hpc,", "AllowAccounts=HPC,")
                                  .replace("AllowQos=normal,low,cheap,yawn", "AllowQos=NORMAL,LOW,cheap,YAWN"),
                                  "partition.gpu2": GOOD["partition.gpu2"].replace("DenyAccounts=labx", "DenyAccounts=LabX")})
                cased = gwmod.factsmod.collect(g.slurm_conf(again=True), ["gpu", "gpu2"], lambda n: False)["users"]
                picked = sorted(gwmod.factsmod.collect(g.slurm_conf(), None, lambda n: False, ME)["users"]["alice"])
                try:
                    none_cached = gwmod.factsmod.default_accounts("Current Association Manager state\n\nNo users currently cached in Slurm.\n\n")
                except LookupError as e:
                    none_cached = e
                unread = []
                for text in ("", "Current Association Manager state\n\nUser Records\n\nUser=alice Default=hpc\n"):
                    try:
                        gwmod.factsmod.default_accounts(text)
                    except LookupError:
                        unread.append(text)
                check("scontrol's answer with no user records (\"No users currently cached in Slurm.\": info_assoc_mgr.c) is read as no"
                      " users; its empty answer (a flag it does not know) and a layout not known are not read",
                      none_cached == {} and len(unread) == 2, f"{none_cached} {unread}")
                slurm_settings(**{"partition.gpu2": GOOD["partition.gpu2"].replace("DenyQos=cheap", "DenyQos=cheap,YAWN")})
                denied = sorted(gwmod.factsmod.collect(g.slurm_conf(again=True), None, lambda n: False, ME)["users"]["alice"])
                built, real = {"parents": 0, "account_lists": 0}, (gwmod.factsmod.parents, gwmod.factsmod.account_lists)

                def counted(name, f):
                    def call(*a):
                        built[name] += 1
                        return f(*a)
                    return call
                slurm_settings()
                gwmod.factsmod.parents, gwmod.factsmod.account_lists = counted("parents", real[0]), counted("account_lists", real[1])
                try:
                    everyone = gwmod.factsmod.collect(g.slurm_conf(again=True), ["gpu", "gpu2"], lambda n: False)["users"]
                finally:
                    gwmod.factsmod.parents, gwmod.factsmod.account_lists = real
                slurm_settings(**{"partition.gpu": GOOD["partition.gpu"].replace("AllowAccounts=hpc,hpc2,hpc3,service", "AllowAccounts=nosuch")})
                unknown = gwmod.factsmod.collect(g.slurm_conf(again=True), ["gpu"], lambda n: False)["users"]
                slurm_settings()
                g.slurm_conf(again=True)
                check("a partition's AllowGroups: only users in one of them may use it (this account, in its group, may use gpu; alice, in"
                      " none, may not; nor this account gpu2, whose group nobody is in; nor a user the system does not know)",
                      in_group[ME]["gpu"] is not None and in_group["alice"]["gpu"] is None and in_group[ME]["gpu2"] is None
                      and in_group["zz-not-in-passwd"]["gpu"] is None, f"{in_group[ME]} {in_group['alice']} {in_group.get('zz-not-in-passwd')}")
                check("a partition's AllowGroups naming a group with blanks in its name (slurm.conf takes it quoted, scontrol prints it as"
                      " it is): the partition's line is read whole, and this account, in the next group named, may use it, and alice,"
                      " in neither, may not", spaced[ME]["gpu"] is not None and spaced["alice"]["gpu"] is None, f"{spaced[ME]} {spaced['alice']}")
                check("a partition's AllowGroups is taken as written: 'lab1 ' (a blank after it) is no group, so bob, in lab1, may not use"
                      " it; a second collect sees the user database as it is then (bob no longer found: may not); and in one collect each"
                      " name is looked up once, however many partitions name groups",
                      trailing["bob"]["gpu"] is None and later["bob"]["gpu"] is None and asked and len(asked) == len(set(asked)),
                      f"{trailing['bob']} {later['bob']} {len(asked)} {len(set(asked))}")
                check("a partition's AllowGroups lets in whom slurmctld lists (groups.c, validate_group): the members of a group named and of"
                      " every group with its gid (lab2 and lab1 share one: alice and bob), the users whose primary gid it is (alice, under"
                      " an alias first), only the first group of a name (labdup: alice), members whose own gid has no name (carol); a user"
                      " not listed whose primary group is named, where the list has someone (labgrp: fred); names as written (ALICE:"
                      " nobody), and nobody where it lists no one (solo: not erin, whose primary group it is; rootonly: root is no"
                      " member, so not gus either); a member written as a uid (labnum: bob); a group found by name only (ldaplab: alice); members written with digits that are not ASCII, or with more digits than a uid has, are no uid (labodd: alice only, and nothing fails)",
                      let_in == {"lab2": ["alice", "bob"], "alice": ["alice"], "labdup": ["alice"], "labgrp": ["carol", "fred"], "ALICE": [],
                                 "solo": [], "rootonly": [], "labnum": ["bob"], "ldaplab": ["alice"], "labodd": ["alice"]},
                      str(let_in))
                check("a job script that names no partition goes to the default one, gpu2 here, and its rules hold (erin, whose QoS cheap"
                      " gpu2 denies, may not; alice may)", unnamed["erin"][""] is None and unnamed["alice"][""] is not None,
                      f"{unnamed['erin']} {unnamed['alice']}")
                check("a partition's account names are matched regardless of case, as Slurm does (AllowAccounts=HPC lets in alice and wes;"
                      " DenyAccounts=LabX keeps out dave); an AllowAccounts naming no account Slurm knows lets in everyone (dave)",
                      cased["alice"]["gpu"] is not None and cased["wes"]["gpu"] is not None and cased["dave"]["gpu2"] is None
                      and unknown["dave"]["gpu"] is not None, f"{cased['alice']} {cased['wes']} {cased['dave']} {unknown['dave']}")
                check("a partition's QoS names too (AllowQos=NORMAL,LOW lets alice in with low; the settling role takes gpu, whose AllowQos"
                      " names YAWN, for one of the shared jobs' partitions)", cased["alice"]["gpu"] == dict(qos="low", factor=1.0, static=500.0)
                      and "gpu" in picked, f"{cased['alice']} {picked}")
                check("the settling role leaves out a partition whose DenyQos names the shared jobs' QoS in capitals (DenyQos=cheap,YAWN:"
                      " gpu2)", "gpu2" in picked and "gpu2" not in denied, f"{picked} {denied}")
                check("collecting the facts builds the table of accounts once, and a partition's account lists once, however many users"
                      " (the cost grows with the users, not with users times accounts)", built == {"parents": 1, "account_lists": 2}
                      and len(everyone) > 20, f"{built} {len(everyone)}")
                d2 = {u: g.eligible(u, g.models["g2"]) for u in ("alice", "dave", "erin")}
                check("a partition that denies an account or a QoS (DenyAccounts, DenyQos): those users cannot use its model",
                      d2["dave"] is None and d2["erin"] is None and d2["alice"] is not None, str(d2))
                check("the QoS term of a user's lowest QoS: PriorityWeightQOS x its priority / the highest one (low 10 -> 500, normal 20 -> 1000)",
                      [el[u] for u in ("alice", "kate", "lena")] == [dict(qos="low", factor=1.0, static=500.0),
                                                                    dict(qos="normal", factor=1.0, static=1000.0),
                                                                    dict(qos="low", factor=1.0, static=500.0)], str(el))
                check("of a user's QoS, the lowest is the one the others can preempt, though its priority is higher (ravi: b1, priority 15,"
                      " UsageFactor 0.7, under a1, priority 5)", el["ravi"] == dict(qos="b1", factor=0.7, static=750.0), str(el["ravi"]))
                hugo = g.eligible("hugo", g.models["m1"])
                check("of a user's QoS that neither preempts the other and have the same priority, the lowest is the cheaper (hugo: half,"
                      " UsageFactor 0.5, not whole, 1.0)", hugo == dict(qos="half", factor=0.5, static=1000.0), str(hugo))

                def terms(change):  # (kate's, alice's) QoS and association terms with Slurm's settings changed
                    slurm_settings(scontrol_config=change(GOOD["scontrol_config"]))
                    g._conf = None
                    g.update_facts(True)
                    got = g.eligible("kate", g.models["m1"])["static"], g.eligible("alice", g.models["m1"])["static"]
                    slurm_settings()
                    g._conf = None
                    g.update_facts(True)
                    return got
                flat = terms(lambda c: c.replace("PriorityFlags = ", "PriorityFlags = NO_NORMAL_QOS"))
                check("with PriorityFlags NO_NORMAL_QOS, Slurm does not divide the QoS's priority: neither does the gateway (alice: 1000 x 10)",
                      flat == (20000.0, 10000.0), str(flat))
                assoc = terms(lambda c: c.replace("PriorityWeightAssoc = 0", "PriorityWeightAssoc = 1000"))
                undivided = terms(lambda c: c.replace("PriorityWeightAssoc = 0", "PriorityWeightAssoc = 1000").replace("PriorityFlags = ", "PriorityFlags = NO_NORMAL_ASSOC"))
                check("the association term: PriorityWeightAssoc x its Priority / the highest in the cluster (kate: 50 of 100 -> + 500),"
                      " not divided with NO_NORMAL_ASSOC (+ 50000)", assoc == (1500.0, 500.0) and undivided == (51000.0, 500.0), f"{assoc} {undivided}")
                open(os.path.join(W, "slurm", "sshare"), "w").write("labx|mona|0.9\nhpc|alice|0.5\nhpc|kate|0.5\nhpc|lena|0.56\nhpc|mona|0.2\n"
                                                                    "hpc|nina|0.0\nhpc|pia|0.1\nhpc|quin|0.3\nhpc|olaf|0.4\n")
                g.update_facts(True)
                want = {"alice": 5000, "kate": 5000, "lena": 5600, "mona": 2000, "nina": 0, "pia": 1000, "quin": 3000, "olaf": 4000}
                check("the fair-share term: weight x FairShare of the default account's association (mona: hpc, whose row sshare lists"
                      " after her labx row)", all(abs(g.fsterm.get(u, -1) - v) < 1e-6 for u, v in want.items()), str(g.fsterm))
                ff = os.path.join(W, "facts-r.json")  # a settling role's facts: bob's settled use moves him ahead of alice
                json.dump(dict(g.facts, t=time.time(), fsterm={"alice": 9000.0, "bob": 1000.0 + 9000.0}), open(ff, "w"))
                g.facts_path, collected = ff, g.facts
                g.update_facts(False)
                from_file = (g.fsterm.get("bob"), g.eligible("alice", g.models["m1"]) == collected["users"]["alice"][g.models["m1"].partition or ""])
                with mock.patch.object(gwmod, "log") as lg:
                    json.dump(dict(g.facts, t=time.time(), settled={"t": time.time(), "why": "the fair-share Slurm computes is not reproduced"}), open(ff, "w"))
                    os.utime(ff, ns=(time.time_ns(), time.time_ns() + 2 * 10 ** 9))  # (seen as changed: written within one tick of the clock
                    g.update_facts(False)                                             # the filesystem stamps files with, it would not be)
                    g.update_facts(False)
                    json.dump(dict(g.facts, t=time.time(), settled={"t": time.time(), "why": "Slurm's fair-share is not reproduced since 10:00:00",
                                                                    "waiting": True}), open(ff, "w"))
                    os.utime(ff, ns=(time.time_ns(), time.time_ns() + 5 * 10 ** 9))  # (seen as changed)
                    g.update_facts(False)
                said_settle = [c.args[0] for c in lg.call_args_list if "did not settle" in c.args[0]]
                said_wait = [c.args[0] for c in lg.call_args_list if "waits for Slurm's next priority cycle" in c.args[0]]
                os.utime(ff, (time.time() - 3600, time.time() - 3600))
                json.dump(dict(g.facts, t=time.time() - 3600), open(ff, "w"))
                g.update_facts(False)
                old_said = g.facts_err or ""
                os.remove(ff)
                g.update_facts(False)  # gone: the facts read before stay
                kept, gone_said = g.fsterm.get("bob"), g.facts_err
                g.facts_path = None
                g.update_facts(True)
                check("with a settling role, the facts come from its file (bob's settled use: 10000), read again when it changes;"
                      " when it was written long ago it is used and logged, when it cannot be read the facts read before stay (no"
                      " refusal because the settling role is slow)",
                      from_file == (10000.0, True) and "more than 600 s ago" in old_said and kept == 10000.0 and gone_said,
                      f"{from_file} {old_said!r} {kept} {gone_said!r}")
                check("with a settling role whose last run did not settle, the gateway logs it once (use is recorded but does not count);"
                      " one that waits for Slurm's next cycle is logged as waiting", len(said_settle) == 1 and "not reproduced" in said_settle[0]
                      and len(said_wait) == 1 and "since 10:00:00" in said_wait[0], f"{said_settle} {said_wait}")
                check("the half-life of usage is Slurm's (28 days here)", g.meter.hl == 28 * 86400, str(g.meter.hl))
                own = {"job": "1", "host": "127.0.0.1", "port": 9, "secret": "x", "ready": True}
                oj = subprocess.run(FS + ["sbatch", "--parsable", "-J", "yawn-own-m1", os.path.join(W, "bin", "sleep.sh")],
                                    env={**ENV, "FAKESLURM_USER": "ann"}, capture_output=True, text=True).stdout.strip()
                time.sleep(1.5)
                g.own[("ann", "m1")] = dict(own, job=oj, beat=time.monotonic())
                with mock.patch.object(gwmod, "log"):
                    g.update_facts(False)
                    kept = ("ann", "m1") in g.own
                    fs("scancel", oj)
                    time.sleep(1.5)
                    g.update_facts(False)
                check("own job: the registration lasts while Slurm lists the job, and goes when the job has ended (its heartbeats no"
                      " longer count)", kept and ("ann", "m1") not in g.own, f"{kept} {g.own}")
                open(os.path.join(W, "slurm", "assoc_mgr_users"), "w").write("UserName=x(1) DefAcct=hpc\n")
                with mock.patch.object(gwmod, "log") as lg:
                    before_ = g.facts
                    try:
                        g.update_facts(True)
                        raised = None
                    except Exception as e:  # noqa: BLE001 (any error that escapes is the failure)
                        raised = repr(e)
                os.remove(os.path.join(W, "slurm", "assoc_mgr_users"))
                said_u = [c.args[0] for c in lg.call_args_list if "flags=users" in c.args[0]]
                check("without a settling role, slurmctld's user records in a layout it cannot read: the gateway says so once and keeps the"
                      " facts it read before", raised is None and len(said_u) == 1 and g.facts is before_, f"{raised} {said_u}")
                g.own[("ann", "m1")] = dict(own, beat=time.monotonic() - g.beat_ttl_s - 1)
                stale = g.own_backend("ann", "m1")
                g.own[("ann", "m1")] = dict(own, beat=time.monotonic(), ready=False)
                unready = g.own_backend("ann", "m1")
                g.own[("ann", "m1")] = dict(own, beat=time.monotonic())
                fresh = g.own_backend("ann", "m1")
                check("own job: a worker whose last heartbeat is older than beat_ttl_s, or whose server is not ready, is not used, and its"
                      " job is named (its user's requests are not sent to the shared model); a fresh one is used",
                      stale == (None, own["job"]) and unready == (None, own["job"]) and fresh[0] and fresh[1] is None,
                      f"{stale} {unready} {fresh}")
                m1 = g.models["m1"]
                m1.backend = dict(own, beat=time.monotonic() - g.beat_ttl_s - 1)
                stale = m1.fresh_backend()
                m1.backend = dict(own, beat=time.monotonic())
                fresh = m1.fresh_backend()
                m1.backend = None
                check("shared job: a worker whose last heartbeat is older than beat_ttl_s is not used; a fresh one is", stale is None and fresh,
                      f"{stale} {fresh}")
                m1.running_since = ("77", time.monotonic() - 12, True)  # job 77 has run for 12 s when its worker says it is ready
                m1.set_backend(dict(own, job="77", beat=time.monotonic()))
                first = m1.load_s
                m1.set_backend(dict(own, job="77", beat=time.monotonic()))  # it says so again with every heartbeat
                same = m1.load_s
                m1.ready_t -= 60  # that was a minute ago; the model's next job is ready after 3 s
                m1.running_since = ("78", time.monotonic() - 3, True)
                m1.set_backend(dict(own, job="78", beat=time.monotonic()))
                again, m1.backend, m1.running_since = m1.load_s, None, None
                check("the time loading takes is seen (12 s), not again at the job's next heartbeat, and again for the model's next"
                      " job (3 s)", same == first and
                      first and 11 < first < 13 and again and 2 < again < 4, f"{first} {same} {again}")
                m1.job = {"id": "88", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                m1.running_since = ("88", time.monotonic() - 4000, True)
                m1.set_backend(dict(own, job="88", beat=time.monotonic()))
                m1.housekeeping()  # it serves (it has answered for an hour)
                m1.backend["beat"] -= 100  # now its heartbeat is late
                m1.housekeeping()
                kept = m1.stopping is None
                m1.served = ("88", time.monotonic() - m1.start_timeout_s - 1)  # it has not served for start_timeout_s
                m1.inflight = 1  # a request was sent to it
                m1.housekeeping()
                kept_sent = m1.stopping is None
                m1.inflight = 0
                m1.housekeeping()
                gone = m1.stopping == "88" and not (m1.failure and m1.failure[0] == "88")
                m1.job = m1.backend = m1.running_since = m1.stopping = m1.served = m1.failure = None
                m1.job = {"id": "86", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                m1.running_since = ("86", time.monotonic() - 4000, True)
                m1.set_backend(dict(own, job="86", beat=time.monotonic()))
                m1.served = ("86", time.monotonic() - 4000)  # first seen serving an hour ago, and serving ever since
                m1.housekeeping()
                m1.backend["beat"] -= 100  # a moment ago its heartbeat stopped
                m1.housekeeping()
                long_kept = m1.stopping is None
                m1.job = {"id": "85", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}  # the next job, loading
                m1.running_since, m1.backend, m1.ready_job = ("85", time.monotonic() - 10, True), None, None
                m1.served = ("86", time.monotonic() - m1.start_timeout_s - 100)  # (the last job served long ago: not this one's time)
                m1.housekeeping()
                next_kept = m1.stopping is None
                m1.job = {"id": "84", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}  # (after a restart)
                m1.running_since, m1.served = ("84", time.monotonic() - 4000, False), None
                m1.set_backend(dict(own, job="84", beat=time.monotonic(), ready=False))  # its worker reports again, not answering
                m1.backend["beat"] -= 100
                m1.housekeeping()
                restart_gone = m1.stopping == "84" and not (m1.failure and m1.failure[0] == "84")
                m1.job = m1.backend = m1.running_since = m1.stopping = m1.served = m1.failure = m1.ready_job = None
                check("served is the job's own and seen at every look: one that served for an hour and stopped a moment ago is kept, the"
                      " next job is not timed from the last one; after a restart, a job whose worker reports (it registers only once its"
                      " server answered) served, so its timeout is no failure",
                      long_kept and next_kept and restart_gone, f"{long_kept} {next_kept} {restart_gone}")
                check("a job that served and then stops answering is not cancelled as 'never ready'; once it has not served for"
                      " start_timeout_s and no request is sent to it, it is cancelled, not as a failure (the next request asks for a new"
                      " job)", kept and kept_sent and gone, f"{kept} {kept_sent} {gone}")
                g.standby_why = "partition gpu: every other QoS allowed on its nodes (low) can preempt yawn"
                n_sb = int(fs("count"))
                g.slurm_ok_t = time.monotonic()  # (Slurm answers: the state says why no job is started)
                st_unsafe = g.models["zz"].state()
                extra_refused = gwmod.Model("zz", g.models["zz"].c, g, primary=g.models["zz"], index=5)._submit() is None
                m1.job = {"id": "69", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                m1.running_since = ("69", time.monotonic() - 50, True)
                m1.set_backend(dict(own, job="69", beat=time.monotonic()))
                serving_status, serving_pick = m1.status()[0], m1.take()
                m1.inflight = 1
                m1.housekeeping()
                unsafe_kept = m1.stopping is None
                m1.inflight, m1.active = 0, 1  # a request of the model held (it will be told why)
                m1.housekeeping()
                held_kept = m1.stopping is None
                m1.active = 0
                m1.housekeeping()
                unsafe_gone = m1.stopping == "69"
                m1.job = m1.backend = m1.running_since = m1.stopping = None
                m1.job = {"id": "68", "state": "PENDING", "reason": "Resources", "node": "", "start": "N/A"}  # it waits for a GPU
                m1.housekeeping()
                waiting_gone = m1.stopping == "68"
                m1.job = m1.stopping = None
                m1.grow_after = 0.0
                try:  # (40 requests not sent yet, one job serving: two more would be asked for)
                    with mock.patch.object(gwmod.Model, "_submit", side_effect=AssertionError("no job is to be asked for")), \
                            mock.patch.object(m1, "unmet", return_value=(40, 1)):
                        m1.grow()
                    grow_kept = m1.grow_after == 0.0
                except AssertionError:
                    grow_kept = False
                g.standby_why = None
                check("while Slurm's settings would not take a shared job's GPU back at once, no shared job is started (the reply says"
                      " so, kind paused), none is sent to though it serves, no extra job is asked for, and one is let go once no request for"
                      " it is in the gateway (sent to it, or held), running or waiting",
                      st_unsafe[0] == "paused" and "can preempt yawn" in st_unsafe[2]["reason"] and extra_refused
                      and int(fs("count")) == n_sb and serving_status == "paused" and serving_pick == (None, None) and grow_kept
                      and unsafe_kept and held_kept and unsafe_gone and waiting_gone,
                      f"{st_unsafe} {n_sb} {fs('count')} {serving_status} {serving_pick} {grow_kept} {unsafe_kept} {held_kept} {unsafe_gone}"
                      f" {waiting_gone}")
                slurm_settings(sacctmgr_qos=GOOD["sacctmgr_qos"].replace("low|00:00:00|yawn,cheap|", "low|00:00:00|cheap|"))
                g.check_standby()
                broken = g.standby_why
                kept_unread = []
                gwmod.log.reset_mock()
                for fail in ("sacctmgr_fails", "partition_fails"):  # slurmdbd does not answer; the partitions cannot be read
                    open(os.path.join(W, "slurm", fail), "w").write("")
                    g.check_standby()
                    g.check_standby()
                    kept_unread.append(g.standby_why == broken)
                    os.remove(os.path.join(W, "slurm", fail))
                said_unread = [c for c in gwmod.log.call_args_list if "cannot read Slurm's settings to check" in str(c)]
                slurm_settings()
                g.check_standby()
                check("the gateway reads again, while it runs, the settings the shared jobs' place rests on: a QoS that can no longer"
                      " preempt the shared one is seen, and said (what is needed, but what is so); when they cannot be read (slurmdbd, or"
                      " the partitions), what was known stays and that is said once; set right, it is seen too",
                      broken and "these QoS cannot preempt yawn: low" in broken and kept_unread == [True, True]
                      and len(said_unread) == 1 and g.standby_why is None, f"{broken} {kept_unread} {said_unread} {g.standby_why}")
                m1.job = {"id": "66", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                m1.running_since = ("66", time.monotonic() - 50, True)
                m1.set_backend(dict(own, job="66", beat=time.monotonic()))
                m1.active = 1  # a request of the model is held, or waits for a slot
                m1.housekeeping(wanted=True)
                busy_kept = m1.stopping is None
                m1.active, m1.inflight = 0, 1  # one was sent to this job
                m1.housekeeping(wanted=True)
                sent_kept = m1.stopping is None
                m1.inflight = 0
                m1.housekeeping(wanted=True)
                idle_gone = m1.stopping == "66"
                m1.job = m1.backend = m1.running_since = m1.stopping = None
                check("an idle shared job is let go for another model's waiting one; one with a request for it in the gateway is not"
                      " (held, waiting for a slot, or sent to it)", busy_kept and sent_kept and idle_gone, f"{busy_kept} {sent_kept} {idle_gone}")
                x2 = gwmod.Model("m1", m1.c, g, primary=m1, index=2)  # another job of the same model, waiting for a GPU
                x2.job = {"id": "70", "state": "PENDING", "reason": "Resources", "node": "", "start": "N/A"}
                m1.job = {"id": "71", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                same = g.could_help(m1, x2, "node")
                m1.job = None
                check("a job of the same model never lets another go for it (they would only trade places)", same is False, str(same))
                gone = []
                for beat_age, ready in ((0, False), (100, True)):  # loading or not answering its checks; not heard from
                    m1.job = {"id": "67", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                    m1.running_since = ("67", time.monotonic() - 50, True)
                    m1.set_backend(dict(own, job="67", beat=time.monotonic(), ready=ready))
                    m1.backend["beat"] -= beat_age
                    m1.housekeeping(wanted=True)
                    gone.append(m1.stopping == "67")
                    m1.job = m1.backend = m1.running_since = m1.stopping = None
                check("an idle shared job is let go for another model's waiting one whether it is ready or not (loading, its server not"
                      " answering, its worker silent)", gone == [True, True], str(gone))
                waits = []
                for reason in ("Resources", "Priority", "Nodes required for job are DOWN, DRAINED or reserved for jobs in higher priority"
                               " partitions", "ReqNodeNotAvail, Reserved for maintenance", "ReqNodeNotAvail, UnavailableNodes:n3",
                               "AssocMaxJobsLimit", "QOSGrpGRES", "MaxJobsPerAccount", "Licenses", "None", "submitted", "Reservation",
                               "BeginTime", "Dependency", "DependencyNeverSatisfied", "JobArrayTaskLimit", "InvalidAccount",
                               "InvalidQOS", "BurstBufferOperation", "JobHeldUser", "JobHeldAdmin", "job requeued in held state",
                               "PartitionTimeLimit", "PartitionNodeLimit", "PartitionConfig", "PartitionDown", "PartitionInactive",
                               "QOSUsageThreshold", "MaxMemPerLimit"):
                    m1.job = {"id": "65", "state": "PENDING", "reason": reason, "node": "", "start": "N/A"}
                    waits.append(m1.waits_for_room())
                m1.job = None
                m1.job = {"id": "65", "state": "PENDING", "reason": "None", "node": "", "start": "N/A"}
                m1.submitted = {"job": "65", "mark": "", "t": time.monotonic()}  # the gateway submitted it just now
                just = m1.waits_for_room()
                m1.job = dict(m1.job, reason="Resources")  # Slurm has looked at it already
                looked = m1.waits_for_room()
                m1.job = dict(m1.job, reason="None")
                m1.submitted["t"] -= 100  # long ago, and Slurm has still given it no reason
                later = m1.waits_for_room()
                m1.job = m1.submitted = None
                check("a job the gateway submitted less than hold_s ago, still without a reason, lets no idle job go yet (Slurm takes"
                      " a moment to look at it); one with a reason (Resources) does at once; later, without one, on any node",
                      (just, looked, later) == (None, "node", "any"), f"{just} {looked} {later}")
                check("where idle jobs make room for a waiting one: its partition's nodes when Slurm says it waits for nodes (Resources,"
                      " Priority, ReqNodeNotAvail), any node otherwise (a limit, licenses, no reason yet: None), none when Slurm is sure"
                      " not to start it now (its start time, a dependency, an array limit, an invalid account or QoS, a hold, the"
                      " partition's limits or state, the QoS's usage threshold, the memory limit per node)",
                      waits == ["node"] * 5 + ["any"] * 7 + [None] * 17, str(waits))
                class Cleared(type(g)):  # (test) as if the poller or the key socket set a cache back to None right after a read
                    @property
                    def keys(self):
                        return self.__dict__.pop("keys", None)

                    @keys.setter
                    def keys(self, v):
                        self.__dict__["keys"] = v
                key = g.key_for("alice")
                g.user("Bearer " + key)  # the keys file is read and remembered
                g.__class__ = Cleared
                try:
                    seen = (g.user("Bearer " + key), (g.eligible("alice", g.models["m1"]) or {}).get("qos"))
                except Exception as e:  # noqa: BLE001
                    seen = repr(e)
                g.__class__ = gwmod.Gateway
                g.__dict__.setdefault("keys", None)
                check("a cache another thread may set back to None (the keys) is read once: no internal error",
                      seen == ("alice", "low"), str(seen))
                m1.job = {"id": "68", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                g.node_cache = {}
                unknown = g.could_help(m1, types.SimpleNamespace(partition="nope", primary=None), "node")  # Slurm cannot say its nodes
                remembered = ("nope", True) in g.node_cache
                elsewhere = g.could_help(m1, types.SimpleNamespace(partition="gpu2", primary=None), "node")  # n2 only
                m1.job = None
                check("when Slurm cannot say which nodes a partition has, an idle job could make room (it is let go) and nothing is"
                      " remembered; one on a node outside the waiting job's partition could not",
                      (unknown, remembered, elsewhere) == (True, False, False), f"{unknown} {remembered} {elsewhere}")
                m1.job = {"id": "69", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                g.node_cache = {("gpu2", True): {"n2"}}  # the waiting job's partition is known; the running job's node is not
                open(os.path.join(W, "slurm", "scontrol_fails"), "w").close()
                try:
                    blind = g.could_help(m1, types.SimpleNamespace(partition="gpu2", primary=None), "node")
                except Exception as e:  # noqa: BLE001
                    blind = repr(e)
                os.remove(os.path.join(W, "slurm", "scontrol_fails"))
                m1.job, g.node_cache = None, {}
                check("when Slurm cannot say which nodes a running idle job is on, it could make room (it is let go)", blind is True, str(blind))
                conf_file = os.path.join(W, "slurm", "scontrol_config")
                kept = open("usage.json").read() if os.path.exists("usage.json") else None
                json.dump({"usage": {"tess": 100.0}, "t": time.time() - 28 * 86400}, open("usage.json", "w"))  # down 28 days
                os.rename(conf_file, conf_file + ".away")  # Slurm cannot be asked when this gateway starts
                try:
                    g2 = gwmod.Gateway({"listen": "127.0.0.1:1", "key_socket": SOCK, "models": {"m1": {"sbatch": SB}}})
                finally:
                    os.rename(conf_file + ".away", conf_file)
                before, back = g2.meter.hl, g2.meter.usage.get("tess")
                g2.refresh()
                after, decayed = g2.meter.hl, g2.meter.usage.get("tess")
                slurm_settings(scontrol_config=GOOD["scontrol_config"].replace("PriorityDecayHalfLife = 28-00:00:00",
                                                                               "PriorityDecayHalfLife = 14-00:00:00"))
                g2.refresh()
                changed = g2.meter.hl
                slurm_settings()
                if kept is None:
                    os.remove("usage.json")
                else:
                    open("usage.json", "w").write(kept)
                check("Slurm's half-life is used once Slurm can be asked; none is guessed while it cannot (usage does not decay then)",
                      before is None and after == 28 * 86400, f"{before} {after}")
                check("the usage read back decays for the time the gateway was down once the half-life is known (28 days at 28: half)",
                      back == 100.0 and decayed and 49 < decayed < 51, f"{back} {decayed}")
                check("Slurm's settings are read again: a changed half-life is followed", changed == 14 * 86400, str(changed))
                zz = g.models["zz"]
                zz.observe({"id": "99", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}, time.monotonic())
                zz.set_backend(dict(own, job="99", beat=time.monotonic()))
                seen = (zz.ready_job, zz.load_s, zz.ready_t)
                zz.job = zz.backend = zz.running_since = zz.ready_job = None
                check("a job already running when the gateway started is ready, but neither timed for loading nor 'ready just now'",
                      seen == ("99", None, 0.0), str(seen))

                def order_of(arrivals, gap=0.2):  # the order in which the waiting users get the one slot
                    fq, got = gwmod.FairQueue(1, g.ahead), []
                    fq.acquire("x", 5)  # the slot, taken; the others start waiting, in the order given
                    ts = [threading.Thread(target=lambda u=u: (fq.acquire(u, 10, job=el[u]), got.append(u), fq.release())) for u in arrivals]
                    for th in ts:
                        th.start()
                        time.sleep(gap)
                    fq.release()
                    for th in ts:
                        th.join()
                    return got
                o1, o1b = order_of(("alice", "lena", "kate")), order_of(("kate", "alice", "lena"))
                check("order: first a QoS that can preempt the other's (kate's normal), then the priority (lena 5600 + 500 before alice"
                      " 5000 + 500), whoever came first", o1 == o1b == ["kate", "lena", "alice"], f"{o1} {o1b}")
                fq, got = gwmod.FairQueue(1, g.ahead), []
                fq.acquire("x", 5)
                late = threading.Thread(target=lambda: (fq.acquire("alice", 10, job=dict(el["alice"], t=time.monotonic())), got.append("came later"), fq.release()))
                early = threading.Thread(target=lambda: (fq.acquire("alice", 10, job=dict(el["alice"], t=time.monotonic() - 5)), got.append("came first"), fq.release()))
                late.start()
                time.sleep(0.2)
                early.start()  # held 5 s while the model loaded, then it starts waiting for a slot
                time.sleep(0.2)
                fq.release()
                late.join()
                early.join()
                check("order: by when the request came (time held while the model loads counts), not when it started waiting for a slot",
                      got == ["came first", "came later"], str(got))
                slurm_settings(scontrol_config=GOOD["scontrol_config"].replace("PriorityWeightAge = 0", "PriorityWeightAge = 10000")
                               .replace("PriorityMaxAge = 7-00:00:00", "PriorityMaxAge = 00:00:10"))
                g._conf = None
                o2 = order_of(("alice", "lena"), gap=1.0)
                now_ = time.monotonic()
                capped = (g.ahead({"qos": "low", "user": "nobody1", "static": 100.0, "t": now_ - 15, "seq": 2},
                                  {"qos": "low", "user": "nobody2", "static": 0.0, "t": now_ - 20, "seq": 1}))
                slurm_settings()
                g._conf = None
                check("order: the age term stops at PriorityMaxAge (both waited longer than 10 s: the same 10000, so the higher QoS and"
                      " association terms go first, though the other came 5 s earlier)", capped is True, str(capped))
                now_ = time.monotonic()
                qa_ = {"qos": "other", "user": "nobody1", "static": 10000.0, "t": now_, "seq": 2}
                qb_ = {"qos": "cheap", "user": "nobody2", "static": 3000.0, "t": now_ - 5, "seq": 1}
                check("order: of QoS that differ but neither preempts the other's (other, cheap), the higher priority goes first, not who"
                      " came first", "cheap" not in g.preempts.get("other", ()) and "other" not in g.preempts.get("cheap", ())
                      and g.ahead(qa_, qb_) is True and g.ahead(qb_, qa_) is False, f"{g.preempts}")
                check("order: the age term counts (alice waited 1 s longer: + 1000 of PriorityWeightAge 10000 over PriorityMaxAge 10 s,"
                      " more than lena's 600 of fair-share)", o2 == ["alice", "lena"], str(o2))
                r = subprocess.run(FS + ["sbatch", "--parsable", "-J", "yawn-zz", os.path.join(W, "bin", "sleep.sh")],
                                   env={**ENV, "FAKESLURM_USER": "mallory"}, capture_output=True, text=True)
                time.sleep(1.5)
                g.poll_once()
                check("someone else's job with the model's job name is not taken for the gateway's own (squeue -u)",
                      g.models["zz"].job is None, str(g.models["zz"].job))
                fs("scancel", r.stdout.strip())
                open(os.path.join(W, "slurm", "pend"), "w").write("3600")  # kept waiting: Slurm does not get to it
                waiting = fs("sbatch", "--parsable", "-J", "yawn-zz", os.path.join(W, "bin", "sleep.sh"))
                os.remove(os.path.join(W, "slurm", "pend"))
                running = fs("sbatch", "--parsable", "-J", "yawn-zz", os.path.join(W, "bin", "sleep.sh"))
                time.sleep(2)
                g.poll_once()
                check("of two jobs with the model's job name, the running one is taken", (g.models["zz"].job or {}).get("id") == running,
                      f"{g.models['zz'].job} waiting={waiting} running={running}")
                zj = g.models["zz"]
                premark = (zj.job or {}).get("mark") == "" and g.shared_job(zj, running, g.shared_token("zz")) is zj
                check("a job submitted without a comment (from before marks: squeue shows (null)) is known by the model's token",
                      premark, f"{zj.job}")
                zj.submitted = {"job": running, "mark": "ab12", "t": 0.0}  # the gateway gave it a mark Slurm does not show
                gwmod.log.reset_mock()
                g.poll_once()
                g.poll_once()
                said = [c for c in gwmod.log.call_args_list if "not the mark the gateway gave it" in str(c)]
                zj.submitted = None
                check("a job Slurm shows with another comment than the mark the gateway gave it is said in the log, once (a job_submit"
                      " plugin that changes it: after a restart its worker could not register)", len(said) == 1, str(said))
                fs("scancel", waiting)
                fs("scancel", running)
                zz = g.models["zz"]
                open(os.path.join(W, "bin", "die.sh"), "w").write("#!/bin/bash\nsleep 2\nexit 1\n")  # it fails by itself after 2 s
                extra = fs("sbatch", "--parsable", "-J", "yawn-zz+2", os.path.join(W, "bin", "die.sh"))  # left from before a restart
                time.sleep(1)
                g.poll_once()
                found = [x.index for x in zz.extras]
                time.sleep(2.5)
                g.poll_once()
                held_back = zz.grow_after > time.monotonic()
                zz.grow_after = 0.0
                check("an extra job of a model is found again in squeue (as after a restart); one that ends by itself before it serves"
                      " stops the asking for a while", found == [2] and not zz.extras and held_back, f"{found} {zz.extras} {held_back}")
                x7 = gwmod.Model("zz", zz.c, g, primary=zz, index=7)  # an extra job Slurm stopped before it served
                x7.job, x7.slurm_stopped = {"id": "77", "state": "PENDING", "reason": "None", "node": "", "start": "N/A"}, "77"
                zz.extras.append(x7)
                g.poll_once()
                check("an extra job that Slurm stopped is no failure: asking goes on", not zz.extras and zz.grow_after == 0.0,
                      f"{zz.extras} {zz.grow_after}")
                asked = []
                for case in ("coming", "serving", "none"):  # a model of 2 slots; three requests of it not sent yet
                    zs = seated(gwmod.Model("zz", zz.c, g), 2)
                    if case == "coming":  # its first job waits for a GPU
                        zs.job = {"id": "81", "state": "PENDING", "reason": "Resources", "node": "", "start": "N/A"}
                    elif case == "serving":  # its first job serves, both slots free
                        zs.job = {"id": "82", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                        zs.running_since = ("82", time.monotonic(), True)
                        zs.set_backend(dict(own, job="82", beat=time.monotonic()))
                    zs.active = 3
                    zs.grow()
                    asked.append(len(zs.extras))
                    for x in zs.extras:
                        fs("scancel", x.job["id"])
                check("as many more jobs as the requests not sent yet need beyond the free slots, at once: 3 over 2 slots with the"
                      " first job on its way -> 1 more; with it serving (2 free) -> 1 more; with no job at all -> none (the first job's"
                      " own submission does that)", asked == [1, 1, 0], str(asked))
                t0 = time.time()  # the jobs those asked for end first (they would be found again as zz's extra jobs)
                while any(n.startswith("yawn-zz+") for n in fs("squeue", "-h", "-o", "%j").split()) and time.time() - t0 < 10:
                    time.sleep(0.3)
                g.poll_once()
                zz.extras, zz.grow_after = [], 0.0
                xf = gwmod.Model("zz", zz.c, g, primary=zz, index=8)  # an extra job that became ready just now
                xf.job = {"id": "86", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                xf.running_since = ("86", time.monotonic() - 5, True)
                xf.set_backend(dict(own, job="86", beat=time.monotonic()))
                zz.extras.append(xf)
                g.poll_once()  # squeue has no job 86: it ended right after it became ready
                check("an extra job that dies right after it became ready is a failure: none is asked for a while",
                      xf not in zz.extras and zz.grow_after > time.monotonic(), f"{zz.extras} {zz.grow_after}")
                zz.extras, zz.grow_after = [], 0.0
                n0 = int(fs("count"))
                zd = seated(gwmod.Model("zq", zz.c, g), 2)  # (a name no config has: its jobs are not the poller's)
                xd = gwmod.Model("zq", zd.c, g, primary=zd, index=2)  # the first job is gone; an extra job loads
                xd.job = {"id": "91", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                xd.running_since = ("91", time.monotonic(), True)
                zd.extras.append(xd)
                zd.load_s = 12  # the model's last job took 12 s to load
                st = zd.status()
                check("the model's first job is gone and an extra job loads: a request is told that job's state, with the model's"
                      " loading time (about 12 s), and no new first job is submitted",
                      st[0] == "loading" and st[2]["id"] == "91" and 10 <= st[1] <= 12 and zd.job is None and int(fs("count")) == n0,
                      f"{st} {zd.job} +{int(fs('count')) - n0}")
                xd.job = None  # it is gone meanwhile (the poller saw it end)
                st = xd.state()
                check("an extra job that is gone does not submit itself from a request (the model's first job answers)",
                      st is None and int(fs("count")) == n0, f"{st} +{int(fs('count')) - n0}")
                asked = []
                for case in ("stopping", "silent"):  # one slot, free: the first job serves; two requests not sent yet
                    zs = seated(gwmod.Model("zq", zz.c, g), 1)
                    zs.job = {"id": "83", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                    zs.running_since = ("83", time.monotonic(), True)
                    zs.set_backend(dict(own, job="83", beat=time.monotonic()))
                    xs = gwmod.Model("zq", zs.c, g, primary=zs, index=2)
                    xs.job = {"id": "84", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                    xs.running_since = ("84", time.monotonic(), True)
                    if case == "stopping":
                        xs.slurm_stopped = "84"  # Slurm is stopping it
                    else:
                        xs.ready_job = "84"  # it served; its worker answers no more (no fresh backend)
                    zs.extras.append(xs)
                    zs.active = 2
                    zs.grow()
                    asked.append(len(zs.extras) - 1)
                    for x in zs.extras[1:]:
                        fs("scancel", x.job["id"])
                check("an extra job Slurm is stopping, or one that served and stopped answering, is not on its way: one more job is"
                      " asked for (two requests, one free slot)", asked == [1, 1], str(asked))
                zc = seated(gwmod.Model("zq", zz.c, g), 2)
                zc.job = {"id": "85", "state": "PENDING", "reason": "Resources", "node": "", "start": "N/A"}  # waits for a GPU
                zc.active = 3  # three requests held for the model: none waits for a slot (no job serves yet)
                zc.grow()
                xc = zc.extras[0] if zc.extras else None
                if xc:
                    xc.housekeeping(short=zc.unmet()[0])  # as the poller calls it
                check("an extra job not running yet is kept while requests held for the model need it (none waits for a slot yet)",
                      xc and xc.stopping is None and xc.job, f"{zc.extras} {xc and xc.stopping}")
                for x in zc.extras:
                    fs("scancel", x.job["id"])
                a = fs("sbatch", "--parsable", "-J", "yawn-zz", os.path.join(W, "bin", "sleep.sh"))  # one Slurm is stopping
                time.sleep(1)
                fs("state", a, "COMPLETING")
                open(os.path.join(W, "slurm", "pend"), "w").write("30")
                b = fs("sbatch", "--parsable", "-J", "yawn-zz", os.path.join(W, "bin", "sleep.sh"))  # the new one, waiting
                os.remove(os.path.join(W, "slurm", "pend"))
                zz.submitted = {"job": b, "mark": "", "t": 0.0}
                g.poll_once()
                followed = zz.job and zz.job["id"]
                zz.submitted = zz.job = zz.running_since = None
                fs("scancel", a)
                fs("scancel", b)
                check("two jobs of a model's name in squeue (one being stopped, the new one): the gateway follows the one it submitted",
                      followed == b, f"{followed} stopping={a} new={b}")
                n0 = int(fs("count"))
                zb = seated(gwmod.Model("zq", zz.c, g), 2)  # Slurm stops the first job; an extra job loads
                zb.job = {"id": "92", "state": "COMPLETING", "reason": "None", "node": "n1", "start": "N/A"}
                zb.slurm_stopped = "92"
                xb = gwmod.Model("zq", zb.c, g, primary=zb, index=2)
                xb.job = {"id": "93", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                xb.running_since = ("93", time.monotonic(), True)
                zb.extras.append(xb)
                st = zb.status()
                check("while Slurm stops the model's first job, an extra job that loads answers for the model; no new first job",
                      st[0] == "loading" and st[2]["id"] == "93" and int(fs("count")) == n0, f"{st} +{int(fs('count')) - n0}")
                t0 = time.time()  # the two jobs of zz cancelled above end first (they would be followed as live ones)
                while "yawn-zz" in fs("squeue", "-h", "-o", "%j").split() and time.time() - t0 < 10:
                    time.sleep(0.3)
                itself, only_running, got, want = ("COMPLETED", "FAILED", "OUT_OF_MEMORY"), ("PREEMPTED", "TIMEOUT", "NODE_FAIL"), [], []
                for end in ("COMPLETED", "FAILED", "OUT_OF_MEMORY", "CANCELLED", "PREEMPTED", "TIMEOUT", "NODE_FAIL", "BOOT_FAIL", "DEADLINE"):
                    for seen in ("RUNNING", "CONFIGURING", "PENDING"):  # what the poller saw of the job before it ended
                        if seen != "RUNNING":
                            open(os.path.join(W, "slurm", "pend"), "w").write("30")
                        jid = fs("sbatch", "--parsable", "-J", "yawn-zz", os.path.join(W, "bin", "sleep.sh"))
                        if seen != "RUNNING":
                            os.remove(os.path.join(W, "slurm", "pend"))
                        if seen == "CONFIGURING":
                            fs("state", jid, "CONFIGURING")
                        zz.job = zz.running_since = zz.slurm_stopped = zz.ran = None
                        zz.submitted = {"job": jid, "mark": "", "t": 0.0}
                        g.poll_once()
                        before = zz.job and zz.job["state"]
                        fs("end", jid, end)
                        g.poll_once()
                        got.append((end, seen, before, zz.job is None, zz.slurm_stopped == jid))
                        want.append((end, seen, seen, True, end not in itself and (seen != "PENDING" or end in only_running)))
                zz.job = zz.running_since = zz.slurm_stopped = zz.ran = zz.submitted = None
                check("each of Slurm's end states: the ended job is not followed as a live one; it was stopped (no broken model) when it"
                      " did not end by itself and had its nodes (seen running or configuring, or an end Slurm gives only to a running job)",
                      got == want, str([g_ for g_, w_ in zip(got, want) if g_ != w_]))
                zr = seated(gwmod.Model("zq", zz.c, g), 1)  # one slot a job: the first job serves, so does an extra job
                xr = gwmod.Model("zq", zr.c, g, primary=zr, index=2)
                for x, jid in ((zr, "96"), (xr, "97")):
                    x.job = {"id": jid, "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                    x.running_since = (jid, time.monotonic(), True)
                    x.set_backend(dict(own, job=jid, beat=time.monotonic()))
                zr.extras.append(xr)
                zr.resize_queue()
                zr.queue.acquire("alice", 1)  # a request on the first job
                zr.inflight = 1
                zr.slurm_stopped = "96"  # Slurm stops the first job; the request finishes on it meanwhile
                zr.resize_queue()
                zr.active = 1
                short = zr.unmet()[0]
                t0 = time.monotonic()
                got = zr.queue.acquire("bob", 2)  # a new request: the extra job's slot is free
                waited = time.monotonic() - t0
                check("requests finishing on a job Slurm stops keep their slots: a new request takes a serving job's free slot at"
                      " once, and none is counted as unmet (no extra job asked for)", got == "ok" and waited < 0.5 and short == 0,
                      f"{got} {waited:.1f}s unmet={short}")
                xs = gwmod.Model("zz", zz.c, g, primary=zz, index=9)  # the gateway cancelled it: not ready in time
                xs.job = {"id": "98", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                xs.failure, xs.slurm_stopped, xs.stopping = ("98", time.monotonic()), "98", "98"  # its worker said "stopped by Slurm"
                zz.extras, zz.grow_after = [xs], 0.0
                g.poll_once()
                check("an extra job the gateway cancelled because it did not become ready is a failure, though its worker said"
                      " 'stopped by Slurm' (it says so on any SIGTERM): none is asked for a while", xs not in zz.extras and
                      zz.grow_after > time.monotonic(), f"{zz.extras} {zz.grow_after}")
                zz.extras, zz.grow_after = [], 0.0
                jc = fs("sbatch", "--parsable", "-J", "yawn-zz", os.path.join(W, "bin", "sleep.sh"))
                fs("state", jc, "COMPLETING")  # Slurm stops it (no word from a worker)
                zz.submitted = {"job": jc, "mark": "", "t": 0.0}
                g.meter.start("r-c", "alice", jc, 1.0)
                time.sleep(0.5)
                g.poll_once()
                time.sleep(1.0)
                booked = g.meter.end("r-c")
                zz.job = zz.running_since = zz.submitted = None
                fs("scancel", jc)
                check("a job the poller sees COMPLETING books its requests no further (Slurm counts no usage then): about 0.5 s of 1.5",
                      0.3 < booked < 1.2, f"{booked:.2f}")
                zb2 = gwmod.Model("zq", zz.c, g)
                zb2.job = {"id": "99", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                zb2.running_since = ("99", time.monotonic(), True)
                zb2.slurm_stopped = "99"
                zb2.set_backend(dict(own, job="99", beat=time.monotonic()))  # a heartbeat that came after its worker's word
                check("a job Slurm stops does not serve, though a heartbeat after its worker's word says it is ready", zb2.ready() is None,
                      str(zb2.ready()))
                zo = seated(gwmod.Model("zq", zz.c, g), 2)  # two slots a job: the first job and an extra job serve
                xo = gwmod.Model("zq", zo.c, g, primary=zo, index=2)
                for x, jid in ((zo, "100"), (xo, "101")):
                    x.job = {"id": jid, "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                    x.running_since = (jid, time.monotonic(), True)
                    x.set_backend(dict(own, job=jid, beat=time.monotonic()))
                zo.extras.append(xo)
                zo.resize_queue()
                for i in range(4):  # two requests on each job, as the handler sends them
                    zo.queue.acquire(f"u{i}", 1)
                    zo.take()
                got = {}
                ws = [threading.Thread(target=lambda n=n: got.update({n: zo.queue.acquire(n, 3)})) for n in ("w1", "w2")]
                for w in ws:
                    w.start()
                time.sleep(0.3)  # two wait for a slot
                zo.slurm_stopped = "100"  # Slurm stops the first job; its two requests finish on it
                zo.resize_queue()
                for _ in range(2):
                    zo.end()  # as the handler ends a request: the job's count, then the slot
                    zo.queue.release()
                time.sleep(0.3)
                handed = sum(1 for v in got.values() if v == "ok")
                for w in ws:
                    w.join()
                check("requests that finish on a job Slurm stops do not hand their slots to the serving job beyond its slots"
                      " (two waiting requests stay waiting: the extra job already has its two)", handed == 0 and zo.queue.slots == 2,
                      f"handed={handed} slots={zo.queue.slots} running={zo.queue.running}")
                zp = seated(gwmod.Model("zp", zz.c, g), 1)  # one slot a job: the first job and an extra job serve
                xp = gwmod.Model("zp", zp.c, g, primary=zp, index=2)
                for x, jid in ((zp, "110"), (xp, "111")):
                    x.job = {"id": jid, "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                    x.running_since = (jid, time.monotonic(), True)
                    x.set_backend(dict(own, job=jid, beat=time.monotonic()))
                zp.extras.append(xp)
                slow = gwmod.Model.begin  # (a slow count: two requests granted together look while the first one counts)
                took = []
                with mock.patch.object(gwmod.Model, "begin", lambda self, b, *a: (time.sleep(0.2), slow(self, b, *a))[1]):
                    ts = [threading.Thread(target=lambda: took.append(zp.take()[0])) for _ in range(2)]
                    for th in ts:
                        th.start()
                    for th in ts:
                        th.join()
                full = zp.take()  # both jobs have their one request now
                check("two requests granted together take two jobs' slots, not one job's last slot twice (picked and counted at"
                      " once); with every slot taken, no job is picked", len(took) == 2 and {id(x) for x in took} == {id(zp), id(xp)}
                      and zp.inflight == xp.inflight == 1 and full == (None, None),
                      f"{[x and x.index for x in took]} {zp.inflight} {xp.inflight} {full}")

                def pair(n, slots):  # two jobs of a model `n` that serve, `slots` a job; the queue counted
                    a = seated(gwmod.Model(n, zz.c, g), slots)
                    e = gwmod.Model(n, a.c, g, primary=a, index=2)
                    for x, jid in ((a, n + "1"), (e, n + "2")):
                        x.job = {"id": jid, "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                        x.running_since = (jid, time.monotonic(), True)
                        x.set_backend(dict(own, job=jid, beat=time.monotonic()))
                    a.extras.append(e)
                    a.resize_queue()
                    return a, e
                zr2, xr2 = pair("zr2", 2)
                took = []
                with mock.patch.object(gwmod.Model, "begin", lambda self, b, *a: (time.sleep(0.2), slow(self, b, *a))[1]):
                    ts = [threading.Thread(target=lambda: took.append(zr2.take()[0])) for _ in range(2)]
                    for th in ts:
                        th.start()
                    for th in ts:
                        th.join()
                check("two requests granted together go to two jobs also when one job has room for both (each to the job with the"
                      " fewest in flight, as near alone as in its user's own job: the payment is shared per job)",
                      len(took) == 2 and {id(x) for x in took} == {id(zr2), id(xr2)} and zr2.inflight == xr2.inflight == 1,
                      f"{[x and x.index for x in took]} {zr2.inflight} {xr2.inflight}")
                zt, xt = pair("zt", 1)
                with mock.patch.object(gwmod.Model, "begin", lambda self, b, *a: False if self is zt else slow(self, b, *a)):
                    got = zt.take()  # the job with the fewest in flight starts stopping as it is picked
                check("a job that starts stopping as it is picked is passed over for the next one that serves", got[0] is xt and
                      xt.inflight == 1 and zt.inflight == 0, f"{got[0] and got[0].index} {zt.inflight} {xt.inflight}")
                zu, xu = pair("zu", 1)
                yu = gwmod.Model("zu", zu.c, g, primary=zu, index=3)  # a third job of it, serving too
                yu.job = {"id": "zu3", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                yu.running_since = ("zu3", time.monotonic(), True)
                yu.set_backend(dict(own, job="zu3", beat=time.monotonic()))
                zu.extras.append(yu)
                zu.resize_queue()
                zu.queue.acquire("u1", 1)
                first = zu.take()  # one request on the first job
                for x in (xu, yu):
                    x.backend["beat"] = time.monotonic() - g.beat_ttl_s - 1  # two jobs' heartbeats lapse: they no longer serve
                let = zu.queue.acquire("u2", 1)  # the queue still counts their free slots (the poller has not counted again)
                none = zu.take()
                zu.queue.release()  # as the handler gives the slot back, to look again a second later
                later = zu.queue.acquire("u3", 0.5)
                check("when jobs stop answering, a request let through to their free slots finds none; the slots are counted"
                      " again then (one job serves: one slot), so the next requests wait for a slot (Slurm's order) instead of"
                      " being let through to none", first[0] is zu and let == "ok" and none == (None, None)
                      and zu.queue.slots == 1 and later == "timeout",
                      f"{first[0] and first[0].index} {let} {none} slots={zu.queue.slots} {later}")
                z8 = gwmod.Model("z8", {"sbatch": SEQ8}, g)
                x8 = gwmod.Model("z8", z8.c, g, primary=z8, index=2)
                z8.extras.append(x8)
                for x, jid in ((z8, "z81"), (x8, "z82")):
                    x.job = {"id": jid, "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                    x.running_since = (jid, time.monotonic(), True)
                    x.set_backend(dict(own, job=jid, beat=time.monotonic(), seats=8))  # its worker says 8
                z8.resize_queue()
                w8 = {"qos": None, "static": 0.0, "user": "u8", "t": g.started, "places": 1, "factor": 1.0}
                sent = [z8.take(dict(w8), f"z8-{i}")[0] for i in range(17)]  # (each in its job's copy of the places)
                check("the running gateway sends a job no more than its server runs at once, as its worker says when it registers"
                      " (8): the queue lets 16 through to two jobs, and the 17th finds no place (it would not start before them)",
                      z8.cap() == x8.cap() == 8 and z8.queue.slots == 16 and z8.inflight == x8.inflight == 8 and sent[-1] is None,
                      f"seats={z8.cap()} queue={z8.queue.slots} {z8.inflight} {x8.inflight} {sent[-1]}")
                z8.queue.running, z8.active, z8.grow_after = 16, 20, 0.0  # both jobs full; 20 requests not sent yet
                before = len(z8.extras)
                with mock.patch.object(gwmod.Model, "_submit", lambda self: True):
                    z8.grow()
                check("the extra jobs asked for are counted with the number its jobs said too (20 waiting requests, 8 a job: 3 more"
                      " jobs)", len(z8.extras) - before == 3, f"{len(z8.extras) - before}")
                z8.extras[before:] = []
                for i in range(17):
                    g.meter.end(f"z8-{i}")
                hd = os.path.join(W, "inproc", "h")  # the handler, end to end: a request let through to no place looks again
                os.makedirs(hd, exist_ok=True)
                os.chdir(hd)
                json.dump({"k-ha": "alice", "k-hb": "bob", "k-hc": "carol"}, open("keys.json", "w"))
                gh = gwmod.Gateway({"listen": "127.0.0.1:1", "key_socket": SOCK, "models": {"zh": {"sbatch": SEQ1}}})
                gh.place = ("QoS", "yawn")
                gh.facts = {"users": {u: {"gpu": {"qos": "low", "factor": 1.0, "static": 100.0 if u == "carol" else 0.0}}
                                      for u in ("alice", "bob", "carol")},  # (Slurm would start carol's job first)
                            "preempts": {}, "fsterm": {}, "own": {}, "t": time.time()}
                gh.slurm_ok_t = time.monotonic() + 10 ** 6  # (Slurm "answers": no poller runs here)
                lk, busy, came = threading.Lock(), [0, 0], []  # requests on the serving job now, and at most; whose came in order

                class Slow(BaseHTTPRequestHandler):  # stands in for the serving job's worker: 4 s an answer
                    def do_POST(self):
                        who = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))["messages"][0]["content"]
                        with lk:
                            came.append(who)
                            busy[0] += 1
                            busy[1] = max(busy)
                        time.sleep(4)
                        with lk:
                            busy[0] -= 1
                        b = json.dumps({"id": "x", "choices": []}).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(b)))
                        self.end_headers()
                        self.wfile.write(b)

                    def log_message(self, *a):
                        pass
                wk = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
                wk.daemon_threads = True
                threading.Thread(target=wk.serve_forever, daemon=True).start()
                zh = gh.models["zh"]
                xh = gwmod.Model("zh", zh.c, gh, primary=zh, index=2)
                zh.extras.append(xh)
                for x, jid in ((zh, "h1"), (xh, "h2")):
                    x.job = {"id": jid, "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                    x.running_since = (jid, time.monotonic(), True)
                    x.set_backend({"job": jid, "host": "127.0.0.1", "port": wk.server_address[1], "secret": "s", "ready": True,
                                   "beat": time.monotonic(), "seats": 1})
                zh.resize_queue()  # two slots
                xh.backend["beat"] = time.monotonic() - gh.beat_ttl_s - 1  # the extra job's heartbeat lapses (no poller counts again)
                hs = gwmod.TCPServer(("127.0.0.1", 0), gwmod.make_handler(gh))
                hs.slots = gh.conn_slots
                threading.Thread(target=hs.serve_forever, daemon=True).start()
                hres = {}

                def hreq(key):
                    rq = urllib.request.Request(f"http://127.0.0.1:{hs.server_address[1]}/v1/chat/completions", headers={
                        "Authorization": "Bearer " + key, "Content-Type": "application/json"},
                        data=json.dumps({"model": "zh", "messages": [{"role": "user", "content": key}]}).encode())
                    t = time.monotonic()
                    try:
                        with urllib.request.urlopen(rq, timeout=30) as r:
                            hres[key] = (r.status, round(time.monotonic() - t, 1))
                    except urllib.error.HTTPError as e:
                        hres[key] = (e.code, round(time.monotonic() - t, 1), json.loads(e.read())["error"]["code"])
                ts = [threading.Thread(target=hreq, args=("k-ha",))]
                ts[0].start()
                time.sleep(0.5)  # alice's request is on the serving job (its one slot); bob's is let through to the lapsed one's
                ts.append(threading.Thread(target=hreq, args=("k-hb",)))
                ts[1].start()
                time.sleep(0.5)  # carol comes after bob, and Slurm would start hers first
                ts.append(threading.Thread(target=hreq, args=("k-hc",)))
                ts[2].start()
                for th in ts:
                    th.join()
                hs.shutdown()
                wk.shutdown()
                os.chdir(os.path.join(W, "inproc"))
                check("a request let through to the slot of a job whose heartbeat lapsed, while the model serves, gives the slot"
                      " back and waits in Slurm's order: answered (not turned away as restarting), after a request that came later"
                      " from a user Slurm would start first, and the serving job never runs two",
                      all(hres.get(k, (0,))[0] == 200 for k in ("k-ha", "k-hb", "k-hc")) and came == ["k-ha", "k-hc", "k-hb"]
                      and busy[1] == 1, f"{hres} {came} at most {busy[1]}")
                opened.stop()  # (closed while use of the shared models would count in nobody's priority)
                for x in (zh, xh):
                    x.set_backend({**x.backend, "beat": time.monotonic()})
                st_none, pick_none = zh.status(), zh.take()  # no settling role: no "facts"
                us = os.path.join(W, "inproc", "unsettled.json")
                gh.facts_path, gh.facts_seen = us, None
                json.dump({**json.loads(good_facts), "t": time.time(), "settled": {"t": time.time(), "why": None, "usage_t": time.time(),
                                                                                 "site_own": None, "stage": "observe"}}, open(us, "w"))
                gh.update_facts(full=False)
                st_obs, pick_obs = zh.status(), zh.take()
                json.dump({**json.loads(good_facts), "t": time.time(), "settled": {"t": time.time(), "why": None, "usage_t": time.time(),
                                                                                 "site_own": None, "stage": "write"}}, open(us, "w"))
                os.utime(us, ns=(time.time_ns() + 10 ** 9, time.time_ns() + 10 ** 9))
                gh.update_facts(full=False)
                st_wr = zh.status()
                check("while no settling role is set up, or it is at its observe stage (it shows the values it would write, and writes"
                      " none), use of the shared models would count in nobody's priority: no request is sent to them, the reply says"
                      " why (paused); at its write stage, the model serves",
                      st_none[0] == "paused" and "no settling role" in st_none[2]["reason"] and pick_none == (None, None)
                      and st_obs[0] == "paused" and "observe stage" in st_obs[2]["reason"] and pick_obs == (None, None)
                      and st_wr[0] == "ready", f"{st_none[:1]} {st_none[2].get('reason') if len(st_none) > 2 else ''} {pick_none}"
                      f" {st_obs[:1]} {pick_obs} {st_wr[:1]}")
                # the settling role set what it wrote back to 0 (it says so in the facts)
                json.dump({**json.loads(good_facts), "t": time.time(), "settled": {"t": time.time(), "why": "not reproduced", "stage": "write",
                                                                                 "usage_t": time.time(), "site_own": None, "reset": True}}, open(us, "w"))
                os.utime(us, ns=(time.time_ns() + 2 * 10 ** 9, time.time_ns() + 2 * 10 ** 9))
                gh.update_facts(full=False)
                for x in (zh, xh):
                    x.set_backend({**x.backend, "beat": time.monotonic()})
                st_u, pick_u = zh.status(), zh.take()
                json.dump({**json.loads(good_facts), "t": time.time(), "settled": {"t": time.time(), "why": "Slurm's fair-share is not"
                           " reproduced since 12:00:00", "usage_t": time.time(), "site_own": None, "waiting": True, "stage": "write"}}, open(us, "w"))
                os.utime(us, ns=(time.time_ns() + 3 * 10 ** 9, time.time_ns() + 3 * 10 ** 9))  # (read again: it changed)
                gh.update_facts(full=False)
                st_w = zh.status()
                check("while the settling role has set the SiteFactor it wrote back to 0 (use counts in nobody's priority), no request"
                      " is sent to the shared model: the reply says why (paused, the settling role could not settle); while it only"
                      " waits for Slurm's next priority cycle (the values stay), the model serves",
                      st_u[0] == "paused" and "could not settle (not reproduced)" in st_u[2]["reason"] and pick_u == (None, None)
                      and st_w[0] == "ready" and gh.paused_why is None, f"{st_u[:2]} {st_u[2].get('reason') if len(st_u) > 2 else ''}"
                      f" {pick_u} {st_w[:1]} {gh.paused_why}")
                gh.facts_path = None
                opened.start()
                from yawn_slurm.common import option_pairs, server_says
                said = [server_says(option_pairs(c_.split())) for c_ in (
                    "vllm serve m --max_num_seqs=8 --max-num-seqs 6 -dp 2 --scheduling-policy priority",
                    "vllm serve m --max-num-seqs 8 --max-num-active-seqs 3 --data-parallel-size=2",
                    "vllm serve m --enable-prefix-caching --max-num-seqs 4 --scheduling-policy fcfs --scheduling-policy priority",
                    "vllm serve m --uds /x")]
                check("the worker reads its server's number as vLLM takes its options: the last of each, the smaller of"
                      " --max-num-seqs and --max-num-active-seqs, times its data-parallel size; none without --max-num-seqs",
                      [d["places"] for d in said] == [12, 6, 4, None] and [d["policy"] for d in said] == ["priority", "fcfs", "priority", "fcfs"],
                      str(said))
                pl = [gwmod.places(p_, b_) for p_, b_ in (
                    ("/v1/chat/completions", {"n": 8}), ("/v1/chat/completions", {}), ("/v1/completions", {"prompt": ["a", "b", "c"], "n": 2}),
                    ("/v1/completions", {"prompt": [1, 2, 3]}), ("/v1/embeddings", {"input": ["a", "b"]}),
                    ("/v1/embeddings", {"input": [[1, 2], [3]]}), ("/v1/chat/completions", {"n": True}), ("/v1/chat/completions", {"n": 0}))]
                check("the places a request takes, as vLLM runs it: one for each answer of n, and for each prompt or input of a list (a list of token"
                      " ids is one prompt), one when the body says nothing it would take", pl == [8, 1, 6, 1, 2, 2, 1, 1], str(pl))
                saved_p, saved_f, saved_conf = g.preempts, g.facts, g._conf

                def lowest(**qos):  # the facts' users, each with their lowest QoS in partition gpu
                    g.facts = dict(saved_f, users={u: {"gpu": {"qos": q, "factor": 1.0, "static": 0.0}} for u, q in qos.items()})
                    g._heights = None
                g.preempts = {"high": {"normal", "yawn"}, "normal": {"low", "yawn"}, "low": {"yawn"}}
                lowest(uh="high", un="normal", ul="low")
                nums = {q: g.number({"qos": q, "static": st, "user": "nobody", "t": g.started}, "gpu")
                        for q, st in (("high", 0.0), ("normal", 5000.0), ("low", 9000.0))}
                same = [g.number({"qos": "low", "static": st, "user": "nobody", "t": g.started}, "gpu") for st in (10.0, 20.0)]
                check("a preemption relation written one level down (high -> normal -> low): high gets the smallest number, then normal,"
                      " then low, whatever their priorities (the height in the relation, not how many each preempts); in one QoS,"
                      " the higher priority first; all below 0 (a number a server drops is 0, and goes last)",
                      nums["high"] < nums["normal"] < nums["low"] < 0 and same[1] < same[0] < 0, f"{nums} {same}")
                g.preempts = {"special": {"mid", "yawn"}, "mid": {"base", "yawn"}, "base": {"yawn"}}
                lowest(us="special", ub="base")  # (mid is nobody's lowest)
                via = [g.number({"qos": q, "static": st, "user": "nobody", "t": g.started}, "gpu") for q, st in (("special", 0.0), ("base", 50.0))]
                check("the height counts only the users' lowest QoS of the model's partition (Slurm compares two jobs' QoS directly): a"
                      " chain through a QoS that is nobody's lowest (special -> mid -> base) puts special and base on one level,"
                      " ordered by priority", via[1] < via[0], str(via))
                g.preempts = {"normal": {"guest", "yawn"}, "guest": {"yawn"}, "labb": {"yawn"}}  # (not in levels: labb preempts neither)
                lowest(a="normal", b="guest", c="labb")
                q5 = {u: {"qos": q, "static": st, "user": u, "t": g.started, "seq": i} for i, (u, q, st) in
                      enumerate((("a", "normal", 50.0), ("b", "guest", 10.0), ("c", "labb", 90.0)))}
                by_slurm = [w["user"] for w in sorted(q5.values(), key=functools.cmp_to_key(lambda x, y: -1 if g.ahead(x, y) else 1))]
                by_number = sorted(q5, key=lambda u: g.number(q5[u], "gpu"))
                check("where the users' lowest QoS are not in levels (normal preempts guest; labb preempts neither), the gateway's"
                      " queue keeps Slurm's order (labb's higher priority first: c, a, b), and the server's order is by height (a, c,"
                      " b): only parts waiting in the server may start in another order (--check notes such pairs)",
                      by_slurm == ["c", "a", "b"] and by_number == ["a", "c", "b"], f"{by_slurm} {by_number}")
                g.facts, g._heights = saved_f, None
                g._conf = {"PriorityWeightAge": "4294967295", "PriorityMaxAge": "1-00:00:00"}
                was_started = g.started
                g.started = 3e7  # (as if the machine had been up for a year when the gateway started)
                aged = [g.number({"qos": None, "static": 0.0, "user": "nobody", "t": g.started + d}) for d in (10.0, 20.0)]
                g.started, g._conf = was_started, saved_conf
                check("a request's age counts from the gateway's start, not the machine's: with the largest age weight, two requests"
                      " a year after boot still get two numbers, the older first", aged[0] < aged[1], str(aged))
                mt = gwmod.Meter(os.path.join(W, "inproc", "m.json"), 0)

                def second():  # one more busy second, at once
                    with mt.lock:
                        mt.t -= 1.0
                        mt._tick()
                for rid_, u_, n_, num_ in (("lo", "lo", 4, -10), ("hi1", "hi", 1, -100), ("hi2", "hi", 1, -90)):  # (lo came first)
                    mt.start(rid_, u_, "J", 1.0, places=n_, number=num_, seats=2)
                for _ in range(3):  # lo's two running parts keep their places; the smaller numbers wait for a place to free
                    second()
                lo_paid = mt.end("lo")
                second()  # lo ended: its places go to hi1 and hi2
                hi_paid = mt.end("hi1") + mt.end("hi2")
                mt.start("one", "o", "K", 1.0, places=1, number=-60, seats=8)  # (one place; the 8 parts then take the other 7)
                mt.start("big", "b", "K", 1.0, places=8, number=-50, seats=8)
                second()
                one_paid, big_paid = mt.end("one"), mt.end("big")
                mt.start("s2", "s", "L", 1.0, places=2, number=-50, seats=2)  # a streamed answer of 2 parts holds both places;
                mt.start("w1", "w", "L", 1.0, places=1, number=-10, seats=2)  # a later request waits in the server
                second()
                mt.part_ended("s2")  # one part's finish_reason came: its place goes to w1
                second()
                w_paid, s_paid = mt.end("w1"), mt.end("s2")
                check("a job's second is split by the places its requests hold in the copy of the server's places, by the server's"
                      " rules: a part that runs keeps its place (a later, smaller number waits for one to free, and pays nothing"
                      " meanwhile); one of 8 places and one of 1 sharing 8 seats pay 7/8 and 1/8; a streamed part that ends gives"
                      " its place to the next waiting part",
                      2.9 < lo_paid < 3.1 and 0.9 < hi_paid < 1.1 and abs(one_paid - 0.125) < 0.03 and abs(big_paid - 0.875) < 0.05
                      and 0.4 < w_paid < 0.6 and 1.4 < s_paid < 1.6 and not mt.jobs,
                      f"lo={lo_paid:.3f} hi={hi_paid:.3f} one={one_paid:.3f} big={big_paid:.3f} w={w_paid:.3f} s={s_paid:.3f} {mt.jobs}")
                g.preempts = {"low": {"cheap", "yawn"}, "cheap": {"yawn"}}
                lowest(erin="cheap", alice="low")

                def job_of2(name, seats):  # a model's one serving job, `seats` places
                    z = seated(gwmod.Model(name, zz.c, g), seats)
                    z.job = {"id": name + "1", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                    z.running_since = (name + "1", time.monotonic(), True)
                    z.set_backend(dict(own, job=name + "1", beat=time.monotonic(), seats=seats))
                    z.resize_queue()
                    return z
                za = job_of2("za", 2)
                lo_w = {"qos": "cheap", "static": 0.0, "user": "erin", "t": g.started, "places": 4, "factor": 1.0}
                hi_w = {"qos": "low", "static": 0.0, "user": "alice", "t": g.started, "places": 1, "factor": 1.0}
                a1, a2 = za.take(dict(lo_w), "l1"), za.take(dict(lo_w), "l2")  # two places: the rest of their parts wait in the server
                lo3, over_lo, over_hi = za.take(dict(lo_w), "l3"), za.overtakes(lo_w), za.overtakes(hi_w)
                hs_ = [za.take(dict(hi_w, static=10.0 * i), f"h{i}") for i in range(3)]  # (each before all sent so far)
                check("beyond a server's seats, only a request the server would start before a part waiting there is sent, and no"
                      " more than twice its seats in all: the lower user's third waits in the gateway (no part waits there with a"
                      " larger number); of three requests each before everything sent so far, two go, and the third stops at twice"
                      " the seats",
                      a1[0] is za and a2[0] is za and lo3 == (None, None) and not over_lo and over_hi and hs_[0][0] is za
                      and hs_[1][0] is za and hs_[2] == (None, None) and za.inflight == 4,
                      f"{a1[0] is za} {a2[0] is za} {lo3} {over_lo} {over_hi} {[h_[0] is za for h_ in hs_]} {za.inflight}")
                zb_ = job_of2("zb", 2)
                zb_.take(dict(lo_w), "m1")  # 2 parts run, 2 wait
                b1 = zb_.take(dict(hi_w), "m2")  # a free slot: it waits there first in line
                b2 = zb_.take(dict(hi_w), "m3")  # beyond the seats: one part before it (fewer than 2)
                b3 = zb_.take(dict(hi_w), "m4")  # two parts before it: it would wait behind them, so it waits here
                zc_ = job_of2("zc", 2)
                zc_.take(dict(lo_w, places=1), "n1")
                zc_.take(dict(lo_w, places=1), "n2")  # both places run, nothing waits
                c1 = zc_.overtakes(hi_w)
                check("going beyond the seats needs each part of the rule: not when the parts the server starts before it are as many"
                      " as its seats (though under twice the seats), nor when no part waits there (it would gain nothing)",
                      b1[0] is zb_ and b2[0] is zb_ and b3 == (None, None) and zb_.inflight == 3 and c1 is False,
                      f"{b1[0] is zb_} {b2[0] is zb_} {b3} {zb_.inflight} {c1}")
                for rid_ in ("l1", "l2", "h0", "h1", "m1", "m2", "m3", "n1", "n2"):
                    g.meter.end(rid_)
                zq_ = job_of2("zq1", 4)  # after a backlog, those waiting go one at a time, from the head
                hold_, log_, lk_ = {}, [], threading.Lock()
                rids_ = itertools.count(1000)

                def one_(user, w, tag, x0=zq_):
                    if x0.queue.acquire(user, 20, job={k: v for k, v in w.items() if k != "user"}) != "ok":
                        with lk_:
                            log_.append((tag, "timeout"))
                        return
                    r_ = next(rids_)
                    x_, _b = x0.take(dict(w, user=user), r_)
                    with lk_:
                        log_.append((tag, "ok" if x_ else "none", _b and _b["job"]))
                    if x_:
                        hold_.setdefault(tag, threading.Event()).wait(20)
                        g.meter.end(r_)
                        x_.end(r_)
                    x0.queue.release(placed=x_ is not None)

                def go_(user, w, tag, x0=zq_):
                    threading.Thread(target=one_, args=(user, w, tag, x0), daemon=True).start()
                    time.sleep(0.05)
                go_("erin", dict(lo_w, places=8), "L8")
                for i in range(3):
                    go_("erin", dict(lo_w, places=1), f"L{i}")
                for i in range(10):
                    go_("alice", dict(hi_w), f"H{i}")
                time.sleep(0.3)
                with lk_:
                    first_ = list(log_)
                hold_.setdefault("H0", threading.Event()).set()
                time.sleep(0.5)
                with lk_:
                    after_ = log_[len(first_):]
                check("after a backlog, requests go beyond the seats one at a time, each counted before the next is judged: four of"
                      " the user Slurm starts first go (each with fewer than 4 parts before it), the rest wait; when one ends, the"
                      " next in line (H4) takes its place, and none is let through to find no room",
                      [t[0] for t in first_ if t[0].startswith("H")] == ["H0", "H1", "H2", "H3"] and after_ == [("H4", "ok", "zq11")]
                      and zq_.queue.unplaced == 0, f"{first_} {after_} unplaced={zq_.queue.unplaced}")
                for k_ in [f"H{i}" for i in range(10)] + ["L8", "L0", "L1", "L2"]:
                    hold_.setdefault(k_, threading.Event()).set()
                time.sleep(0.5)
                ze_ = job_of2("ze", 4)  # two jobs: one sent beyond its seats; the other's free seats are used
                xe_ = gwmod.Model("ze", ze_.c, g, primary=ze_, index=2)
                xe_.job = {"id": "ze2", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A"}
                xe_.running_since = ("ze2", time.monotonic(), True)
                xe_.set_backend(dict(own, job="ze2", beat=time.monotonic(), seats=4))
                ze_.extras.append(xe_)
                ze_.resize_queue()
                hold_, log_ = {}, []
                go_("erin", dict(lo_w, places=8), "L8", ze_)
                for i in range(7):
                    go_("erin", dict(lo_w, places=1), f"L{i}", ze_)
                for i in range(8):
                    go_("alice", dict(hi_w), f"H{i}", ze_)
                time.sleep(0.3)
                with lk_:
                    on_b = [t[0] for t in log_ if t[2] == "ze2"]
                    n_ = len(log_)
                for t in on_b:
                    hold_.setdefault(t, threading.Event()).set()  # the second job's requests end
                time.sleep(0.5)
                with lk_:
                    moved = sorted(t[0] for t in log_[n_:] if t[1] == "ok" and t[2] == "ze2")
                check("with two jobs, requests sent beyond one job's seats do not take the other's free seats from the model's slots:"
                      " when the second job's four end, the four waiting requests of the user Slurm starts first go there",
                      len(on_b) == 4 and moved == ["H4", "H5", "H6", "H7"] and ze_.inflight == 8 and xe_.inflight == 4,
                      f"{on_b} {moved} {ze_.inflight} {xe_.inflight} slots={ze_.queue.slots} running={ze_.queue.running}")
                for k_ in [f"H{i}" for i in range(8)] + ["L8"] + [f"L{i}" for i in range(7)]:
                    hold_.setdefault(k_, threading.Event()).set()
                time.sleep(0.5)
                g.preempts, g.facts, g._heights = saved_p, saved_f, None
                from yawn_slurm import common as commonmod, key as keymod
                os.environ["OPENAI_API_KEY"] = "yawn-in-my-shell"
                try:
                    with mock.patch.object(commonmod.subprocess, "run", return_value=types.SimpleNamespace(stdout="77\n", returncode=0,
                                                                                                    stderr="")) as sb_:
                        commonmod.submit("yawn-own-x", "/x.sbatch", {"YAWN_TOKEN": "job-tok"}, None, "1:00:00")
                finally:
                    del os.environ["OPENAI_API_KEY"]
                env_ = sb_.call_args[1]["env"]
                check("llm-up submits its job without the OPENAI_API_KEY of the user's shell (the job needs none; Slurm keeps a job's"
                      " environment, and may record it), and with the rest", "OPENAI_API_KEY" not in env_ and env_.get("YAWN_TOKEN") ==
                      "job-tok" and env_.get("PATH") == os.environ.get("PATH"), str(sorted(env_))[:300])
                order_, real_fsync, real_replace = [], os.fsync, os.replace

                def fsync_(fd):
                    order_.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
                    return real_fsync(fd)

                def replace_(a_, b_):
                    order_.append("replace")
                    return real_replace(a_, b_)
                wp = os.path.join(W, "inproc", "wp.json")
                with mock.patch.object(gwmod.os, "fsync", fsync_), mock.patch.object(gwmod.os, "replace", replace_):
                    gwmod.write_private(wp, "{}")
                check("a file the gateway replaces (usage.json, keys.json, job.secret) reaches the disk before it replaces the old one,"
                      " and its new name after (a power cut leaves the old file or the new, whole)",
                      order_ == ["file", "replace", "dir"] and open(wp).read() == "{}", str(order_))
                g.meter.usage["zoe"] = 12.5
                with mock.patch.object(g, "facts_path", "/x/facts.json"), mock.patch.object(
                        g, "facts", dict(saved_f or {}, settled={"t": 1.7e9, "why": None, "usage_t": 1.7e9, "site_own": None, "stage": "write"})):
                    seen_ = g.usage_of("zoe")
                shown = keymod.usage(seen_)
                shown_none = keymod.usage(dict(seen_, settling=False))
                shown_reset = keymod.usage(dict(seen_, settled={"t": 1.7e9, "why": "a reason", "reset": True, "stage": "write"}))
                shown_obs = keymod.usage(dict(seen_, settled={"t": 1.7e9, "why": None, "stage": "observe"}, closed="the reason"))
                check("llm-key --usage: the user's recorded use (decayed, in the unit of Slurm's usage), when the settling role last made"
                      " it count, or that no settling role is set up, or that it could not settle, or that it is at its observe stage, whether"
                      " the shared models are open, and how to see it in sprio",
                      0 < seen_["usage"] <= 12.5 and shown.startswith("zoe: recorded use of the shared models 12.") and "last counted"
                      " in Slurm's priority at 2023-11-1" in shown and "sprio -u $USER" in shown and "no settling role is set up" in
                      shown_none and "could not settle" in shown_reset and "a reason" in shown_reset and "the shared models are open" in shown
                      and "at its observe stage" in shown_obs and "take no request that does not say how long now: the reason" in shown_obs,
                      shown + " | " + shown_reset + " | " + shown_obs)
                del g.meter.usage["zoe"]
                hl_none = keymod.usage(dict(seen_, halflife_days=None))
                hl_zero = keymod.usage(dict(seen_, halflife_days=0.0))
                kd = tempfile.mkdtemp(prefix="yawn-k-")  # (0700, and short: a socket's path holds 107 bytes at most)
                ks_ = g.key_socket(os.path.join(kd, "k.sock"))
                threading.Thread(target=g.key_server, args=(ks_,), daemon=True).start()

                def ask_(cmd):
                    with socket.socket(socket.AF_UNIX) as c_:
                        c_.connect(os.path.join(kd, "k.sock"))
                        c_.sendall(cmd.encode() + b"\n")
                        return c_.makefile().readline()
                with mock.patch.object(g, "can_be_charged", lambda u: False):
                    lost = ask_("usage"), ask_("get")
                shutil.rmtree(kd, ignore_errors=True)  # (the socket stays open, its thread waiting: closed, it would say so each second)
                check("llm-key --usage answers also a user whose association is gone (their own record alone), while a key is"
                      " refused them; it says when the use is not decayed yet (the half-life not read) or not at all (0)",
                      lost[0].startswith("{") and json.loads(lost[0])["user"] == pwd.getpwuid(os.getuid()).pw_name
                      and lost[1].startswith("ERROR") and "not decayed yet" in hl_none and "half-life is 0" in hl_zero,
                      f"{lost} | {hl_none[:200]} | {hl_zero[:200]}")
                tok = g.job_token("jo-ann", "0123456789abcdef")
                check("an own job's token holds its user and its mark (a user's name may have a dash), and is good for that pair alone",
                      g.job_token_user(tok) == ("jo-ann", "0123456789abcdef") and g.job_token_user(tok.replace("0123", "1123")) is None
                      and g.job_token_user("job-jo-ann-0123456789abcdef-" + "0" * 40) is None and g.old_job_token_user(tok) is None,
                      tok)
                facts_was = g.facts
                mk = {i: str(i) * 16 for i in range(1, 6)}
                tk = {i: "Bearer " + g.job_token("ann", mk[i]) for i in mk}

                def own_(**jobs):  # the running own jobs of ann for m1, as the facts list them: {job id: comment}
                    g.facts = dict(facts_was or {}, own={j[1:]: ["ann", "yawn-own-m1", c] for j, c in jobs.items()})

                def reg_(gw_, t, job, peer="10.0.0.1"):
                    return (gw_.register(t, peer, {"model": "m1", "job": job, "port": 9, "secret": "s"}) or [None, None])[1]

                def host_(gw_):
                    return (gw_.own.get(("ann", "m1")) or {}).get("host")
                own_(j7001=mk[1])
                first_ = reg_(g, tk[1], "7001")
                other_ = reg_(g, tk[2], "7001", "10.9.9.9")  # another job's token, once the job registered
                g.unregister(tk[2], {"model": "m1", "job": "7001"})
                kept_ = host_(g)
                check("a registered own job takes no other token's registration, nor its word that the job ends: the requests stay"
                      " with the job's own worker", first_ is None and other_ and other_[0] == 403 and kept_ == "10.0.0.1",
                      f"{first_} {other_} {kept_}")
                g.unregister(tk[1], {"model": "m1", "job": "7001"})
                own_(j7002=mk[1])  # 7001 ended; a later job of ann's whose comment someone set to 7001's mark
                again_ = reg_(g, tk[1], "7002", "10.9.9.9")
                own_(j7003=mk[3])
                third_ = reg_(g, tk[3], "7003")
                own_(j7003=mk[4])  # its comment set to a mark no job registered with
                beat_ = reg_(g, tk[3], "7003")
                rot_ = reg_(g, tk[4], "7003", "10.9.9.9")
                g.facts = facts_was
                g2_ = gwmod.Gateway({"listen": "127.0.0.1:1", "key_socket": SOCK, "models": {"m1": {"sbatch": SB}}})
                g2_.facts, g2_.job_secret = dict(facts_was or {}, own={"7002": ["ann", "yawn-own-m1", mk[1]]}), g.job_secret
                after_ = reg_(g2_, tk[1], "7002", "10.9.9.9")
                g2_.facts = dict(facts_was or {}, own={"7003": ["ann", "yawn-own-m1", mk[4]]})
                kept3_, rot3_ = reg_(g2_, tk[3], "7003"), reg_(g2_, tk[4], "7003", "10.9.9.9")
                lines_ = open("own_marks.txt").read().splitlines()
                check("an own job's mark is bound to the first job it registered, on disk: set as another job's comment it registers"
                      " nothing there, also after a restart; and a registered job keeps its mark whatever comment is set later (its"
                      " own token still registers, the new comment's does not)",
                      again_ and again_[0] == 403 and third_ is None and beat_ is None and rot_ and rot_[0] == 403
                      and after_ and after_[0] == 403 and kept3_ is None and rot3_ and rot3_[0] == 403
                      and lines_ == [f"{mk[1]} 7001 ann", f"{mk[3]} 7003 ann"], f"{again_} {third_} {beat_} {rot_} {after_} {kept3_} {rot3_} {lines_}")
                open("own_marks.txt", "a").write(f"{mk[5]} 7005 a")  # (a line cut short as it was written)
                cut_ = gwmod.Gateway({"listen": "127.0.0.1:1", "key_socket": SOCK, "models": {"m1": {"sbatch": SB}}}).marks.get(mk[5])
                open("own_marks.txt", "w").write("\n".join(lines_ + ["not a line", ""]))
                try:
                    gwmod.Gateway({"listen": "127.0.0.1:1", "key_socket": SOCK, "models": {"m1": {"sbatch": SB}}})
                    bad_ = "started"
                except SystemExit as e:
                    bad_ = str(e)
                open("own_marks.txt", "w").write("\n".join(lines_) + "\n")
                check("the record of marks: a last line cut short as it was written is left out; any other line not read stops the"
                      " start, saying why", cut_ is None and "own_marks.txt: line 3" in bad_ and "correct or remove that line" in bad_, f"{cut_} {bad_}")
                import hashlib as hashlib_
                import hmac as hmac_
                old_t = "Bearer job-ann-" + hmac_.new(g.job_secret, b"ann", hashlib_.sha256).hexdigest()[:40]  # (as before marks)
                g.own_old.clear()
                own_(j7006=mk[2])
                with_c = reg_(g, old_t, "7006")
                old_with = dict(g.own_old)
                own_(j7007="")
                no_c = reg_(g, old_t, "7007")
                g.facts = facts_was
                check("a token of the form before marks is taken for a job from an earlier llm-up only when Slurm shows the job with no"
                      " comment (its user is then told to start it again); for a job with one, it is refused as any other token",
                      with_c and with_c[0] == 403 and "earlier llm-up" not in with_c[1] and old_with == {}
                      and no_c and no_c[0] == 403 and "earlier llm-up" in no_c[1] and g.own_old == {("ann", "m1"): "7007"},
                      f"{with_c} {old_with} {no_c} {g.own_old}")
                g.own_old.clear()
                eve_env = {**ENV, "FAKESLURM_USER": "eve"}
                forged_c = "x\n999999|bob|yawn-own-m1|" + mk[2]  # a comment, and a name, that each add a line
                je1 = subprocess.run(FS + ["sbatch", "--parsable", "-J", "sleep", "--comment", forged_c, os.path.join(W, "bin", "sleep.sh")],
                                     env=eve_env, capture_output=True, text=True).stdout.strip()
                je2 = subprocess.run(FS + ["sbatch", "--parsable", "-J", "sleep\n999998|bob|yawn-own-m1|" + mk[2],
                                           os.path.join(W, "bin", "sleep.sh")], env=eve_env, capture_output=True, text=True).stdout.strip()
                t0_ = time.time()
                while fs("squeue", "-h", "-t", "RUNNING", "-o", "%i").split().count(je2) == 0 and time.time() - t0_ < 10:
                    time.sleep(0.2)
                naive = fs("squeue", "-h", "-t", "RUNNING", "-o", "%i|%u|%j|%k").splitlines()
                own_seen = gwmod.factsmod.own_jobs(lambda n_: n_.startswith("yawn-own-"))
                fs("scancel", je1)
                fs("scancel", je2)
                check("the running own jobs are read from squeue with an end mark new at every call: a line break in a job's comment"
                      " or name adds no job (here, bob's job 999999 and 999998, which a plain reading by lines would see)",
                      any(ln.startswith("999999|bob|") for ln in naive) and any(ln.startswith("999998|bob|") for ln in naive)
                      and not {"999999", "999998"} & set(own_seen), f"{own_seen} | {naive[-4:]}")
                for f_ in ("usage.json.abc123.tmp", "keys.json.x.tmp", "job.secret.tmp", "other.json.x.tmp"):
                    open(f_, "w").write("{}")
                open("own_marks.txt", "a").write(f"{mk[5]} 70")  # (a line cut short as it was written)
                g.clear_leftovers()
                left_ = sorted(f_ for f_ in os.listdir(".") if f_.endswith(".tmp"))
                marks_ = open("own_marks.txt").read()
                check("at its start the gateway removes the temporary files its writes left when it was killed (usage.json, keys.json,"
                      " job.secret), and no other file, and cuts a line of the record of marks cut short (the next would join it)",
                      left_ == ["other.json.x.tmp"] and marks_ == "\n".join(lines_) + "\n", f"{left_} {marks_!r}")
                def gw_():  # the gateway again, as after a restart (it reads own_marks.txt; one that does not start: why)
                    try:
                        x_ = gwmod.Gateway({"listen": "127.0.0.1:1", "key_socket": SOCK, "models": {"m1": {"sbatch": SB}}})
                    except SystemExit as e:
                        return types.SimpleNamespace(marks={}, job_marks={}, why=str(e))
                    x_.job_secret = g.job_secret
                    return x_

                def own_at(gw_x, jobs, who="ann"):  # {job id: comment}, as the facts list them
                    gw_x.facts = dict(facts_was or {}, own={j: [who if isinstance(who, str) else who[j], "yawn-own-m1", c]
                                                           for j, c in jobs.items()})
                hx = {k: c * 16 for k, c in (("a", "a"), ("b", "b"), ("c", "c"), ("d", "d"), ("e", "e"), ("f", "f"))}
                real_fsync, real_write = os.fsync, os.write
                fails = {"n": 1}

                def fsync_fails_once(fd):
                    if stat.S_ISREG(os.fstat(fd).st_mode) and fails["n"]:
                        fails["n"] -= 1
                        raise OSError(errno.EIO, "Input/output error")
                    return real_fsync(fd)
                own_at(g, {"8001": hx["a"]})
                with mock.patch.object(gwmod.os, "fsync", fsync_fails_once):
                    w1 = reg_(g, "Bearer " + g.job_token("ann", hx["a"]), "8001")
                own_at(g, {"8001": hx["b"]})  # (its comment changed meanwhile: the job is bound to the first mark all the same)
                w_other = reg_(g, "Bearer " + g.job_token("ann", hx["b"]), "8001")
                own_at(g, {"8001": hx["a"]})
                w2 = reg_(g, "Bearer " + g.job_token("ann", hx["a"]), "8001")  # (its worker's next beat writes the line again)
                halves = {"n": 1}

                def write_half(fd, data):  # the disk fills in the middle of the line
                    if halves["n"] and stat.S_ISREG(os.fstat(fd).st_mode):
                        halves["n"] -= 1
                        real_write(fd, data[:len(data) // 2])
                        raise OSError(errno.ENOSPC, "No space left on device")
                    return real_write(fd, data)
                own_at(g, {"8002": hx["c"]})
                with mock.patch.object(gwmod.os, "write", write_half):
                    w3 = reg_(g, "Bearer " + g.job_token("ann", hx["c"]), "8002")
                after_half = open("own_marks.txt").read()
                w4 = reg_(g, "Bearer " + g.job_token("ann", hx["c"]), "8002")
                shorts = {"n": 1}

                def write_short(fd, data):  # a write that takes part of the line, as a write may
                    if shorts["n"] and stat.S_ISREG(os.fstat(fd).st_mode):
                        shorts["n"] -= 1
                        return real_write(fd, data[:7])
                    return real_write(fd, data)
                own_at(g, {"8004": "0" * 15 + "9"})
                with mock.patch.object(gwmod.os, "write", write_short):
                    w5 = reg_(g, "Bearer " + g.job_token("ann", "0" * 15 + "9"), "8004")
                open("own_marks.txt", "a").write(f"{hx['a']} 8001 ann\n")  # (a line written twice: as after a write that seemed to fail)
                g3 = gw_()
                text_ = open("own_marks.txt").read()
                check("own_marks.txt: a write that fails (on disk, or cut short) is cut back and the registration refused (503), the"
                      " job bound in memory all the same (another mark for it is refused); its next registration writes the line"
                      " whole; a line written twice is read once: the gateway starts again with both jobs bound",
                      w1 and w1[0] == 503 and w_other and w_other[0] == 403 and w2 is None and w3 and w3[0] == 503
                      and not after_half.endswith(f"{hx['c'][:8]}") and f"{hx['c']} 8002" not in after_half and w4 is None
                      and text_.count(f"{hx['c']} 8002 ann\n") == 1 and g3.marks.get(hx["a"]) == "8001" and g3.marks.get(hx["c"]) == "8002"
                      and w5 is None and text_.count("0" * 15 + "9 8004 ann\n") == 1,
                      f"{w1} {w_other} {w2} {w3} {after_half[-60:]!r} {w4} {w5} {text_[-160:]!r} {getattr(g3, 'why', '')}")
                own_at(g, {"8003": hx["d"]}, "john smith")
                sp_ = reg_(g, "Bearer " + g.job_token("john smith", hx["d"]), "8003")
                g4 = gw_()
                check("a user whose name has a blank (as some directories give) is recorded and read back at the start",
                      sp_ is None and g4.job_marks.get("8003") == (hx["d"], "john smith"), f"{sp_} {g4.job_marks.get('8003')}")
                own_at(g, {"8001": hx["e"]}, "bob")  # Slurm gave job id 8001 out again, to bob
                reuse_other = reg_(g, "Bearer " + g.job_token("bob", hx["e"]), "8001")
                own_at(g, {"8002": hx["f"]})  # and 8002 to ann again, with a new mark
                reuse_same = reg_(g, "Bearer " + g.job_token("ann", hx["f"]), "8002")
                g5 = gw_()
                check("a job id Slurm gives out again: to another user it is a new job (registered and recorded, also after a"
                      " restart); to the same user it is taken for the job recorded, and the new job is refused, saying to start it"
                      " again (its user's own record is kept: whoever may set comments cannot take a registered job)",
                      reuse_other is None and g5.job_marks.get("8001") == (hx["e"], "bob") and reuse_same and reuse_same[0] == 403
                      and "start it again" in reuse_same[1] and g5.job_marks.get("8002") == (hx["c"], "ann"),
                      f"{reuse_other} {g5.job_marks.get('8001')} {reuse_same} {g5.job_marks.get('8002')}")
                g.own_old.clear()
                own_at(g, {"8002": ""})  # its comment emptied
                old_bound = reg_(g, old_t, "8002")
                check("a token of the form before marks is not taken as one of an earlier llm-up's job for a job in the record of"
                      " marks, though its comment is empty", old_bound and old_bound[0] == 403 and "earlier llm-up" not in old_bound[1]
                      and g.own_old == {}, f"{old_bound} {g.own_old}")
                calls_ = []

                def run_(args, timeout, env=None):
                    calls_.append((args, (env or {}).get("SQUEUE_FORMAT")))
                    return ""
                gwmod.factsmod.records(["squeue", "-h"], "%i|%k", 5, run_)
                gwmod.factsmod.records(["squeue", "-h"], "%i|%k", 5, run_)
                sq_dir = os.path.join(W, "slurm", "squeue_args")
                os.makedirs(sq_dir, exist_ok=True)
                gwmod.factsmod.own_jobs(lambda n_: n_.startswith("yawn-own-"))
                seen_calls = [json.load(open(os.path.join(sq_dir, f_))) for f_ in os.listdir(sq_dir)]
                shutil.rmtree(sq_dir)
                fmts = [c_[1] for c_ in calls_]
                check("squeue is given its format (with the end mark, new at every call) in its environment, not in its arguments,"
                      " which anyone on the host can read while it runs",
                      all("-o" not in c_[0] for c_ in calls_) and fmts[0] != fmts[1]
                      and all(re.fullmatch(r"%i\|%k\|[0-9a-f]{16}", f_ or "") for f_ in fmts) and seen_calls  # (the running gateway's too)
                      and all("-o" not in c_["args"] and not any("|" in a_ for a_ in c_["args"])
                              and re.fullmatch(r".*\|[0-9a-f]{16}", c_["format"]) for c_ in seen_calls)
                      and len({c_["format"] for c_ in seen_calls}) == len(seen_calls), f"{calls_} {seen_calls}")
                slow_ = {"on": True}

                def fsync_slow(fd):
                    if slow_["on"] and stat.S_ISREG(os.fstat(fd).st_mode):
                        time.sleep(0.6)
                    return real_fsync(fd)
                own_at(g, {"8101": hx["e"][:15] + "1", "8102": hx["e"][:15] + "1"})  # (two jobs with one mark as their comment)
                tok_ = "Bearer " + g.job_token("ann", hx["e"][:15] + "1")
                res_ = {}
                with mock.patch.object(gwmod.os, "fsync", fsync_slow):
                    ts_ = [threading.Thread(target=lambda j_=j_: res_.update({j_: reg_(g, tok_, j_)})) for j_ in ("8101", "8102")]
                    for th in ts_:
                        th.start()
                    time.sleep(0.2)
                    t_ob = time.monotonic()
                    g.own_backend("ann", "m1")
                    waited_ob = time.monotonic() - t_ob
                    for th in ts_:
                        th.join()
                g.facts = facts_was
                won = sorted(j_ for j_, r_ in res_.items() if r_ is None)
                check("two registrations at once of one mark for two jobs: one binds, the other is refused; and while its line goes to"
                      " the disk, requests are not held up (the record has a lock of its own)",
                      len(won) == 1 and all(r_ and r_[0] == 403 for j_, r_ in res_.items() if j_ not in won) and waited_ob < 0.3,
                      f"{res_} waited {waited_ob:.2f}s")
                os.environ["SBATCH_ARRAY_INX"] = "0-3"
                try:
                    with mock.patch.object(commonmod.subprocess, "run", return_value=types.SimpleNamespace(stdout="78\n", returncode=0,
                                                                                                    stderr="")) as sb2_:
                        commonmod.submit("yawn-own-x", "/x.sbatch", {}, None, "1:00:00", mark="0" * 16)
                finally:
                    del os.environ["SBATCH_ARRAY_INX"]
                check("llm-up submits its job without the user's SBATCH_ARRAY_INX (it would make an array, whose tasks share one token"
                      " and none registers), and with its mark as --comment", "SBATCH_ARRAY_INX" not in sb2_.call_args[1]["env"]
                      and "--comment" in sb2_.call_args[0][0], str(sb2_.call_args)[:300])
                names_, real_fsync, real_replace = [], os.fsync, os.replace

                def fsync_dir_refused(fd):
                    if stat.S_ISDIR(os.fstat(fd).st_mode):
                        raise OSError(errno.EINVAL, "Invalid argument")
                    return real_fsync(fd)

                def replace_seen(a_, b_):
                    names_.append(os.path.basename(a_))
                    return real_replace(a_, b_)
                wp2 = os.path.join(W, "inproc", "wp2.json")
                errs_ = []

                def writer(i):
                    try:
                        for _ in range(20):
                            gwmod.write_private(wp2, json.dumps({"writer": i, "pad": "x" * 2000}))
                    except Exception as e:  # noqa: BLE001
                        errs_.append(repr(e))
                with mock.patch.object(gwmod.os, "fsync", fsync_dir_refused), mock.patch.object(gwmod.os, "replace", replace_seen):
                    ws_ = [threading.Thread(target=writer, args=(i,)) for i in range(2)]
                    for th in ws_:
                        th.start()
                    for th in ws_:
                        th.join()
                left_ = [f for f in os.listdir(os.path.join(W, "inproc")) if f.startswith("wp2.json.")]
                check("write_private: a filesystem that does not sync a directory is no error (the file is in place); two writers of"
                      " one file at once each write a temporary file of their own, so what is put in place is one of theirs, whole",
                      not errs_ and json.load(open(wp2))["writer"] in (0, 1) and len(names_) == 40 and len(set(names_)) == 40
                      and "wp2.json.tmp" not in names_ and not left_, f"{errs_[:2]} {names_[:3]} {left_}")
                import resource
                soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
                if soft < 2048 <= hard or hard == resource.RLIM_INFINITY:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (2048, hard))
                pa, pb = socket.socketpair()
                os.dup2(pa.fileno(), 1500)  # a client whose socket is past 1023 (select cannot watch it; poll can)
                high = socket.socket(fileno=1500)
                Hc = gwmod.make_handler(g)
                there = Hc.client_gone(types.SimpleNamespace(connection=high))
                pb.close()
                left = Hc.client_gone(types.SimpleNamespace(connection=high))
                high.close()
                pa.close()
                check("whether a client has left is seen also on a socket past descriptor 1023 (poll, not select): there, then gone",
                      there is False and left is True, f"{there} {left}")
                uf_ = os.path.join(W, "inproc", "uu.sbatch")
                open(uf_, "w").write(open(NOSEQ).read())
                zu_ = gwmod.Model("zuu", {"sbatch": uf_}, g)
                zu_.unusable = ("no number", gwmod.fingerprint(uf_))
                g.slurm_ok_t = time.monotonic()
                with zu_.lock:
                    blocked = zu_._submit()
                st_u2 = zu_.state()
                open(uf_, "a").write("# changed\n")
                check("a model whose worker said its job cannot be shared submits no job (and says why) until its job script changes",
                      blocked is None and st_u2[0] == "unusable" and st_u2[2]["reason"] == "no number" and zu_.unusable_why() is None,
                      f"{blocked} {st_u2} {zu_.unusable}")
                said_ = {}
                for case in ("fixed while it waited", "fixed after"):  # a job submitted with a script that cannot be shared
                    sp_ = os.path.join(W, "inproc", "ub.sbatch")
                    open(sp_, "w").write(open(FCFS).read())
                    zb3 = gwmod.Model("zub", {"sbatch": sp_}, g)
                    g.models["zub"] = zb3
                    zb3.submitted = {"job": "U1", "mark": "mk", "t": time.monotonic() - 100, "fp": gwmod.fingerprint(sp_)}
                    zb3.job = {"id": "U1", "state": "PENDING", "reason": "Resources", "node": "", "start": "N/A", "mark": "mk"}
                    time.sleep(0.02)
                    if case == "fixed while it waited":
                        open(sp_, "w").write(open(SB).read())  # (Slurm runs the job with the script as submitted)
                    zb3.observe({"id": "U1", "state": "RUNNING", "reason": "None", "node": "n1", "start": "N/A", "mark": "mk"}, time.monotonic())
                    g.unregister("Bearer " + g.shared_token("zub", "mk"), {"model": "zub", "job": "U1", "why": "fcfs", "unusable": True})
                    zb3.observe(None, time.monotonic(), {"U1": "FAILED"})  # its worker ends (exit 1)
                    with mock.patch.object(gwmod.Model, "_submit", lambda self: "U2"):  # (no job is really submitted)
                        before_ = zb3.state()[0]
                        if case == "fixed after":
                            time.sleep(0.02)
                            open(sp_, "w").write(open(SB).read())
                        after_ = zb3.state()[0]
                    said_[case] = (before_, after_, zb3.failure)
                    del g.models["zub"]
                check("a job script fixed while its job waited is not taken for one that cannot be shared (the fingerprint is the"
                      " script's when the job was submitted), and once fixed, the job that said so is no failure: a new job is"
                      " started at once, not after retry_after_failure_s",
                      said_ == {"fixed while it waited": ("starting", "starting", None), "fixed after": ("unusable", "starting", None)},
                      str(said_))
        finally:
            opened.stop()
            os.chdir(here)
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # ---- usage is measured with a clock that does not jump ----
        mm = gwmod.Meter(os.path.join(W, "split.json"), 7 * 86400)
        mm.start(1, "zed", "m1", 1.0, seats=8)  # (each job's server runs 8 at once: both of m1's run)
        mm.start(2, "zed", "m2", 1.0, seats=8)
        mm.start(3, "amy", "m1", 1.0, seats=8)
        time.sleep(1.0)
        shares = [mm.end(1), mm.end(2), mm.end(3)]
        check("usage: each model's busy second is shared among that model's requests only (zed, on two models at once, pays both)",
              abs(shares[0] - 0.5) < 0.15 and abs(shares[1] - 1.0) < 0.15 and abs(shares[2] - 0.5) < 0.15, str(shares))
        mt = gwmod.Meter(os.path.join(W, "clock.json"), 7 * 86400)
        mt.start(1, "zed", "m", 1.0)
        with mock.patch("time.time", return_value=time.time() + 3600):
            got1 = mt.end(1)
        check("usage: a wall-clock jump of an hour books nothing", got1 < 0.5, f"{got1:.1f}")
        md = gwmod.Meter(os.path.join(W, "decay.json"), 10.0)  # a half-life of 10 s
        md.usage["zed"] = 100.0
        md.t = time.monotonic() - 10.0  # as if 10 s went by
        md.save()
        check("usage decays while the gateway runs, as Slurm decays it (1 - 0.693 / half-life a second: 10 s at a half-life of 10 s"
              " leaves 48.75, not 50)", 48.6 < md.usage["zed"] < 48.9, str(md.usage))
        t1 = json.load(open(os.path.join(W, "decay.json")))["t"]
        time.sleep(1.1)
        md.save()  # nothing used since
        check("usage: saved with the time also when nothing was used (the settling role sees the gateway alive, and decays"
              " from that time)", json.load(open(os.path.join(W, "decay.json")))["t"] > t1 + 1)
        mt.usage["zed"] = 100.0
        mt.save()
        d = json.load(open(os.path.join(W, "clock.json")))
        d["t"] -= 7 * 86400  # saved one half-life ago
        json.dump(d, open(os.path.join(W, "clock.json"), "w"))
        check("usage: across a restart the time down only decays usage",
              abs(gwmod.Meter(os.path.join(W, "clock.json"), 7 * 86400).usage["zed"] - 50.0) < 0.5)
        def refused(text):
            open(os.path.join(W, "clock.json"), "w").write(text)
            try:
                gwmod.Meter(os.path.join(W, "clock.json"), 7 * 86400)
                return False
            except SystemExit as e:
                return "cannot be read" in str(e)
        check("usage: a file without its time (it cannot be decayed), or with a value that is not a number (it would break the next"
              " save), is not used, and the gateway does not start on it (going on would write over it: nobody would pay for what"
              " they used)", refused(json.dumps({"usage": {"zed": 100.0}})) and refused(json.dumps({"t": time.time(), "usage": {"zed": "x"}})))

        # ---- a job cancelled from outside while it waits ----
        fs("busy", "on")
        n0 = int(fs("count"))
        code, _, _ = req("pc")
        jid = job_of("pc")[0]
        fs("scancel", jid)  # someone else cancels it while it waits
        time.sleep(2.5)
        code2, _, b2 = req("pc")
        jid2 = (job_of("pc") or [None])[0]
        check("a waiting job cancelled from outside is not a start-up failure: the next request submits a new one",
              code == 503 and code2 == 503 and "model_queued" in b2 and jid2 not in (None, jid) and int(fs("count")) - n0 == 2,
              f"{code} {code2} {b2[:100]} {jid}->{jid2} +{int(fs('count')) - n0}")
        if jid2:
            fs("scancel", jid2)
        time.sleep(2.5)
        code3, _, b3 = req("pc")
        check("... but two in a row are: no third job at once",
              code3 == 503 and "model_failed" in b3 and int(fs("count")) - n0 == 2, f"{code3} {b3[:100]} +{int(fs('count')) - n0}")
        fs("busy", "off")
        code, _, _ = req("stuck")
        time.sleep(9)
        gone = job_of("stuck") is None
        code2, _, b2 = req("stuck")
        check("a job that runs but never becomes ready is cancelled after start_timeout_s, and not started again at once",
              gone and code2 == 503 and "model_failed" in b2, f"{code} gone={gone} {code2} {b2[:100]}")
        n0 = int(fs("count"))
        req("bad")
        time.sleep(3)
        codes = [req("bad") for _ in range(3)]
        check("a job that dies while starting -> model_failed, one sbatch only",
              all(c[0] == 503 and "model_failed" in c[2] for c in codes) and int(fs("count")) - n0 == 1, f"{[c[0] for c in codes]} +{int(fs('count')) - n0}")
        n0 = int(fs("count"))
        code, _, _ = wait_ok("dy", limit=20)
        time.sleep(7)  # its server dies 4 s after it is ready
        code2, _, b2 = req("dy")
        r = subprocess.run([sys.executable, "-m", "yawn_slurm.worker", "--", "true"], capture_output=True, text=True, timeout=20,
                           env={**ENV, "YAWN_BEAT_S": "0", "YAWN_GATEWAY": "http://127.0.0.1:1", "YAWN_MODEL": "m", "YAWN_TOKEN": "t",
                     "SLURM_JOB_ID": "1"})
        check("the worker refuses a heartbeat interval that is not above 0", r.returncode != 0 and "YAWN_BEAT_S" in r.stderr, r.stderr[-200:])
        beats = []  # (when, ready) of each registration a worker sends to a stand-in gateway

        class Stub(BaseHTTPRequestHandler):
            def do_POST(self):
                d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/gw/register":
                    beats.append((time.monotonic(), d.get("ready")))
                time.sleep(5)  # and answers late: the worker gives up on the answer after half an interval
                try:
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"{}")
                except OSError:  # the worker gave up
                    pass

            def log_message(self, *a):
                pass
        stub = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=stub.serve_forever, daemon=True).start()
        p = subprocess.Popen([sys.executable, "-m", "yawn_slurm.worker", "--", sys.executable, os.path.join(HERE, "fake_vllm.py"), "--uds", "{socket}",
                              "0.2", "5", "0.05", "0", "4"],  # its server stops answering its checks 4 s after it is ready
                             env={**ENV, "YAWN_BEAT_S": "0.5", "YAWN_GATEWAY": f"http://127.0.0.1:{stub.server_address[1]}", "YAWN_MODEL": "m",
                                  "YAWN_TOKEN": "t", "SLURM_JOB_ID": "1"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(8)
        p.terminate()
        p.wait(30)
        stub.shutdown()
        gaps = [round(b[0] - a[0], 2) for a, b in zip(beats, beats[1:])]
        check("a worker whose server hangs, with a gateway slow to answer, still reports at least every three intervals (as not"
              " ready): the gateway, which forgets it after four, never does", len(beats) > 5 and max(gaps) < 1.5 and beats[0][1] is True and beats[-1][1] is False,
              f"{gaps} first={beats[:1]} last={beats[-1:]}")
        check("a job that answers and then dies within a minute is a failure too: model_failed, no new job at once",
              code == 200 and code2 == 503 and "model_failed" in b2 and int(fs("count")) - n0 == 1, f"{code} {code2} {b2[:100]} +{int(fs('count')) - n0}")

        # ---- the shared jobs share one QoS (Slurm does not preempt within it): an idle one lets another model's waiting job in ----
        open(os.path.join(W, "slurm", "gpus"), "w").write("4 yawn-y")  # four GPUs for ya, yb (partition gpu, node n1), yc (gpu2,
        wait_ok("ya", limit=25)                                         # n2) and yd (gpux, also n1)
        wait_ok("yc", limit=25)
        wait_ok("yd", limit=25)
        jya, jyc = (job_of("ya") or [""])[0], (job_of("yc") or [""])[0]  # (a job let go too early fails the check below)

        def stop_yb():
            fs("scancel", (job_of("yb") or [""])[0])
            t0 = time.time()
            while job_of("yb") is not None and time.time() - t0 < 15:
                time.sleep(0.3)
        code, _, _ = wait_ok("yb", limit=25)  # a GPU is free: Slurm starts yb's job when it is submitted
        check("an idle shared job is kept when another model's new job starts at once (a GPU is free)",
              code == 200 and jya and (job_of("ya") or [""])[0] == jya, f"{code} {job_of('ya')} {jya}")
        stop_yb()
        open(os.path.join(W, "slurm", "pend"), "w").write("2")  # Slurm looks at yb's job after 2 s, within hold_s (3 s)
        code, _, _ = wait_ok("yb", limit=25)
        check("an idle shared job is kept while another model's job, submitted less than hold_s ago, has no reason yet",
              code == 200 and jya and (job_of("ya") or [""])[0] == jya, f"{code} {job_of('ya')} {jya}")
        stop_yb()
        open(os.path.join(W, "slurm", "pend"), "w").write("6")  # Slurm gets to yb's job only after 6 s: past hold_s, reason None
        code, _, _ = wait_ok("yb", limit=25)
        os.remove(os.path.join(W, "slurm", "pend"))
        check("once another model's job has had no reason (None) for longer than hold_s, idle shared jobs are let go on any node"
              " (ya, yd; yc on n2)",
              code == 200 and [job_of(x) for x in ("ya", "yc", "yd")] == [None] * 3, f"{code} ya={job_of('ya')} yc={job_of('yc')} yd={job_of('yd')}")
        stop_yb()
        wait_ok("ya", limit=25)
        wait_ok("yc", limit=25)
        wait_ok("yd", limit=25)
        jyc = (job_of("yc") or [""])[0]
        open(os.path.join(W, "slurm", "gpus"), "w").write("3 yawn-y")  # ya, yc and yd hold all three
        # requests until yb answers: held while idle jobs are let go for its job, which Slurm said waits (Resources); one
        # that gives up after hold_s just before yb's job starts is asked again (what is checked is which jobs go)
        code, _, b = wait_ok("yb", limit=40)
        os.remove(os.path.join(W, "slurm", "gpus"))
        check("idle shared jobs on a node of the waiting job's partition are let go (ya; yd, in a partition of another name on"
              " that node); one on another node is kept (yc)", code == 200 and job_of("ya") is None and job_of("yd") is None
              and (job_of("yc") or [""])[0] == jyc and "waits for room" in gwlog(), f"{code} ya={job_of('ya')} yd={job_of('yd')} yc={job_of('yc')} {b[:120]}")
        open(os.path.join(W, "slurm", "gpus"), "w").write("0 yawn-ya")  # ya will not start by itself
        t = threading.Thread(target=lambda: req("ya"))
        t.start()
        t0 = time.time()
        while job_of("ya") is None and time.time() - t0 < 10:
            time.sleep(0.2)
        yaj = (job_of("ya") or [""])[0]
        fs("reason", yaj, "AssocGrpJobsLimit")  # it waits for a limit on the gateway's account, which counts every node
        t0 = time.time()
        while job_of("yc") is not None and time.time() - t0 < 10:
            time.sleep(0.3)
        released = job_of("yc") is None
        os.remove(os.path.join(W, "slurm", "gpus"))
        fs("release", yaj)
        t.join()
        check("a job that waits for a limit on the gateway's account gets an idle job on another node let go (yc, on n2)",
              yaj and released, f"{yaj} yc={job_of('yc')}")
        open(os.path.join(W, "slurm", "gpus"), "w").write("0 yawn-yb")  # yb's job will wait for a GPU on n1
        t = threading.Thread(target=lambda: req("yb"))
        t.start()
        t0 = time.time()
        while (job_of("yb") or ["", "", ""])[2] != "Resources" and time.time() - t0 < 10:
            time.sleep(0.2)
        n_ye = gwlog().count("ye: submitted job")
        code, _, b = req("ye")  # cold: its job loads for 6 s on n1 while the request is held
        kept = gwlog().count("ye: submitted job") == n_ye + 1 and "ye: cancelled" not in gwlog()
        t0 = time.time()
        while job_of("ye") is not None and time.time() - t0 < 10:
            time.sleep(0.3)
        check("a request held while its model loads keeps that job, though another model's job waits for its node; once no"
              " request is in the gateway, the job is let go", code == 200 and kept and job_of("ye") is None,
              f"{code} kept={kept} ye={job_of('ye')} {b[:100]}")
        os.remove(os.path.join(W, "slurm", "gpus"))
        t.join()
        fs("scancel", (job_of("yb") or [""])[0])

        # ---- the settings the shared jobs' place rests on, read again while the gateway runs ----
        said = (gwlog().count("would not take the shared jobs' GPUs back"), gwlog().count("keep the shared jobs behind everyone again"))
        slurm_settings(sacctmgr_qos=GOOD["sacctmgr_qos"].replace("low|00:00:00|yawn,cheap|", "low|00:00:00|cheap|"))
        t0 = time.time()
        while gwlog().count("would not take the shared jobs' GPUs back") == said[0] and time.time() - t0 < 40:
            time.sleep(1)
        code_u, _, b_u = req("gs")
        none_u = job_of("gs") is None
        slurm_settings()
        t0 = time.time()
        while gwlog().count("keep the shared jobs behind everyone again") == said[1] and time.time() - t0 < 40:
            time.sleep(1)
        code_g, _, _ = wait_ok("gs", limit=30)
        check("while it runs, the gateway reads again (every 12 polls) the settings the shared jobs' place rests on: once a QoS can"
              " no longer preempt the shared one, it starts no shared job and says why (503); set right again, it starts one",
              code_u == 503 and "take its GPU back at once" in b_u and none_u and code_g == 200, f"{code_u} {b_u[:200]} {none_u} {code_g}")

        # ---- the user's own job loading: their request waits for it, and nothing goes to the shared model ----
        n_ye = gwlog().count("ye: submitted job")
        out_ye = tool("llm-up", "ye", "--time", "0:10:00")
        t0 = time.time()
        while (job_of("ye", "yawn-own-") or ["", ""])[1] != "RUNNING" and time.time() - t0 < 10:
            time.sleep(0.2)
        time.sleep(2.5)  # (the gateway reads the users' own jobs at every poll; its model loads for 6 s)
        n_led = len(ledger())
        code_y, _, b_y = req("ye", key=k1)
        rec_y = ledger()[n_led:]
        tool("llm-up", "ye", "--stop")
        check("own job: while it loads (running, its worker not registered yet), its user's request is held for it, not sent to the"
              " shared model (they pay for their own job already), and answered by it",
              "submitted job" in out_ye and code_y == 200 and [r["backend"] for r in rec_y] == ["own"] and rec_y[0]["billed"] is None
              and gwlog().count("ye: submitted job") == n_ye, f"{out_ye[-120:]} {code_y} {b_y[:120]} {rec_y} {gwlog().count('ye: submitted job')} {n_ye}")

        out_u = tool("llm-key", "--usage")
        used_u = re.search(r"recorded use of the shared models ([0-9.]+)", out_u)
        saved_u = json.load(open(os.path.join(W, "usage.json")))["usage"]  # (saved every 6 polls: up to 30 s old)
        others_u = sum(v for u_, v in saved_u.items() if u_ != ME)
        check("llm-key --usage shows the caller their own recorded use (the kernel says who asks: as the gateway recorded it, not"
              " anyone else's), when the settling role last made it count, and that the shared models are open",
              out_u.startswith(f"{ME}: recorded use of the shared models ") and used_u and others_u > 2
              and abs(float(used_u.group(1)) - saved_u.get(ME, 0.0)) < 1 and "last counted in Slurm's priority at" in out_u
              and "the shared models are open" in out_u and "sprio -u $USER" in out_u, f"{out_u[-300:]} saved={saved_u}")

        # ---- the settling role at its observe stage: use would count in nobody's priority, so the shared models close ----
        stage_f = os.path.join(os.path.dirname(RUN_FACTS), "fake_settle.stage")
        open(stage_f, "w").write("observe")
        t0 = time.time()
        while "observe stage" not in tool("llm-key", "--usage") and time.time() - t0 < 15:
            time.sleep(0.5)
        out_o = tool("llm-key", "--usage")
        code_o, _, b_o = req("gs")
        os.remove(stage_f)
        t0 = time.time()
        while "the shared models are open" not in tool("llm-key", "--usage") and time.time() - t0 < 15:
            time.sleep(0.5)
        code_w, _, _ = wait_ok("gs", limit=40)
        check("while the settling role is at its observe stage (it writes no value), a request that does not say how long gets a"
              " 503 that says why and names llm-up, and llm-key --usage says the stage and that the shared models take no such"
              " request; at its write stage they serve again",
              code_o == 503 and "model_paused" in b_o and "observe stage" in b_o and "llm-up gs" in b_o
              and "at its observe stage" in out_o and "take no request that does not say how long" in out_o and code_w == 200,
              f"{code_o} {b_o[:300]} | {out_o[-400:]} | {code_w}")

        open(os.path.join(W, "usage.json.zz1.tmp"), "w").write("{}")  # (as the running gateway's own write in progress)
        second = start_gateway(log="gw2.log")  # the same config, in the same place, started again by mistake
        try:
            second.wait(30)
        except subprocess.TimeoutExpired:
            second.kill()
        kept_tmp = os.path.exists(os.path.join(W, "usage.json.zz1.tmp"))
        check("a gateway started by mistake where one runs stops (its port is taken) before it removes anything: the running"
              " one's temporary files stay", second.returncode not in (None, 0) and kept_tmp and "cannot listen" in
              open(os.path.join(W, "gw2.log")).read(), f"{second.returncode} {kept_tmp}")
        os.remove(os.path.join(W, "usage.json.zz1.tmp"))

        # ---- restart: the gateway finds its running job again ----
        wait_ok("m1")
        jid, n0 = job_of("m1")[0], int(fs("count"))
        gw.terminate()
        gw.wait(10)
        gw = start_gateway()
        time.sleep(1.5)
        code, _, b = wait_ok("m1", limit=15)
        check("gateway restart: the running job is used again, no new sbatch", code == 200 and job_of("m1")[0] == jid and int(fs("count")) == n0,
              f"{code} {job_of('m1')} +{int(fs('count')) - n0} {b[:80]}")
        refused = [gwlog().count(f"{n}: sbatch failed") for n in ("q", "s1")]
        check("an extra job Slurm refuses is not asked for again at once (not before retry_after_failure_s)",
              all(0 < c <= 1 for c in refused), str(refused))
        logs = {f: open(os.path.join(W, f)).read() for f in os.listdir(W) if f.endswith(".log")}
        marks = ("request failed: Traceback", "poller: Traceback")  # what the gateway writes when it hits an error of its own
        bad = {f: [t[t.find(k):][:400] for k in marks if k in t] for f, t in logs.items() if any(k in t for k in marks)}
        check("no internal error in any gateway's log (no traceback of a request or of the poller)", logs and not bad, str(bad))
    finally:
        gw.terminate()
        for f in os.listdir(ENV["FAKESLURM_DIR"]):
            if f.startswith("job.") and not f.endswith(".tmp"):
                fs("scancel", f[4:])
        time.sleep(4)
    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
