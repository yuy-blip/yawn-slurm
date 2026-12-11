# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""A tiny stand-in for Slurm in tests. State lives in $FAKESLURM_DIR.

  fakeslurm.py sbatch --parsable -J NAME FILE   -> job id; a supervisor runs FILE (bash) when the job "starts"
  fakeslurm.py squeue -h [-t all] [-u USER] [-n NAME] [-j ID] -o FMT  -> one line per job, FMT with %i %j %T %r %N %S %k
                                               %u %q %a %P %y (nice) %l (the --time given) filled in (as squeue does);
                                               -u: that user's jobs only; -t all:
                                               also the jobs that ended less than MinJobAge ago, with their end state;
                                               without -a, none in a partition with Hidden=YES; without -o or
                                               SQUEUE_FORMAT, SQUEUE_FORMAT2 ("name:0<suffix>,...") with the
                                               tres-per-node/job/task/socket the job asked for (--gres, --gpus...)
  fakeslurm.py scancel ID
  fakeslurm.py scontrol show config | [-a] show partition [NAME] -o  -> the files scontrol_config, partition.NAME (all of them;
                                        without -a, not those with Hidden=YES; the file partition_fails: they cannot be read)
  fakeslurm.py scontrol show hostnames A,B | show job -o ID       -> one name per line | the job, with TRES billing
  fakeslurm.py sacctmgr -n -P show qos|assoc [where user=U cluster=C] format=...
                               -> the columns asked for, of the files sacctmgr_qos, sacctmgr_assoc (every column)
  fakeslurm.py sshare -a -h -P -o COLS         -> the file sshare ("account|user|FairShare"), laid out as sshare does
  fakeslurm.py scontrol show assoc_mgr flags=users [users=U,...]  -> each user's default account in this cluster
                               (their row of this cluster marked Def=Yes in sacctmgr_assoc, else their first;
                               `sacctmgr show user` looks at every cluster, as the real one does)
  fakeslurm.py preempt ID      (test) kill it, PENDING for FAKESLURM_REQUEUE_DELAY s, then queue again (--requeue)
  fakeslurm.py busy on|off     (test) others hold every GPU: pending jobs stay pending (reason Resources)
  fakeslurm.py state ID STATE  (test) set a job's state (e.g. REQUEUE_HOLD); `release` makes it PENDING again
  fakeslurm.py end ID STATE    (test) end the job in that state (e.g. TIMEOUT), as Slurm would: it is killed at once
  fakeslurm.py sprio -h -o FMT  -> the waiting jobs Slurm gives a priority (not held ones), FMT with %i %S (their
                               SiteFactor) filled in
  fakeslurm.py scontrol hold|release ID   a held job never starts and sprio does not list it, as in Slurm
  fakeslurm.py scontrol update JobId=A,B SiteFactor=N   sets it, if FAKESLURM_PRIVILEGED=1 (an Operator); else refused
                               as Slurm refuses an ordinary user. Each job written adds a line to the file `updates`.
                               As scontrol does, each job is its own request: one that has ended (or is named in the
                               file `update_fails`, as if it ended meanwhile) fails with Slurm's words, the others are
                               written, and the exit code is 1
  fakeslurm.py sshare -a -l -P  -> the file `sshare_l` (test); the file `sshare_sleep` = S (test): it takes S seconds
  fakeslurm.py scontrol show assoc_mgr flags=assoc  -> the file `assoc_mgr` (test), else a record for each association
                               in `sshare_l`, with its RawUsage as the usage; the file `assoc_mgr_users` (test): what
                               any other scontrol show assoc_mgr prints (another layout, no users)
  fakeslurm.py sacct ...       -> the file `sacct` (test), as sacct -X -n -P prints it
  the file `gpus` = "N PREFIX" (test): at most N jobs whose names start with PREFIX run at once
  the file `scontrol_fails` (test): every scontrol fails; `sacctmgr_fails`: every sacctmgr and sacct (slurmdbd down);
  `sacct_fails`: sacct alone; `refuses` = command names: they refuse a field they are asked for (after an upgrade)
  the file `refuse` (test): sbatch refuses job names that start with one of its words (like a limit)
  the file `linger` = S (test): a job stopped stays COMPLETING S seconds first
  the file `pend` = S (test): a job submitted now stays not looked at (reason None) for S seconds, not FAKESLURM_PEND
  fakeslurm.py count           (test) how many sbatch calls so far
Env: FAKESLURM_PEND (s before Slurm looks at a new job, default 0), FAKESLURM_REQUEUE_DELAY (default 2),
FAKESLURM_MIN_JOB_AGE (how long an ended job is kept, default 300 as in Slurm).
"""
import json
import os
import pwd
import re
import signal
import subprocess
import sys
import time

D = os.environ["FAKESLURM_DIR"]
PEND = float(os.environ.get("FAKESLURM_PEND", "0"))
DELAY = float(os.environ.get("FAKESLURM_REQUEUE_DELAY", "2"))
GRACE = float(os.environ.get("FAKESLURM_KILL_WAIT", "3"))  # KillWait; the file `killwait` overrides it (tests)
MIN_AGE = float(os.environ.get("FAKESLURM_MIN_JOB_AGE", "300"))
ENDED = ("COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "PREEMPTED", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "OUT_OF_MEMORY")
os.makedirs(D, exist_ok=True)


def path(*p):
    return os.path.join(D, *p)


ASSOC_COLS = ["Account", "User", "QOS", "Partition", "GrpTRES", "MaxJobs", "MaxSubmit", "ParentName", "GrpJobs", "GrpSubmit",
              "GrpTRESMins", "GrpTRESRunMins", "GrpWall", "Cluster", "Priority", "Def", "MaxTRES", "Fairshare"]


def assoc_rows():
    """The rows of sacctmgr_assoc as dicts; a row without a cluster is of this cluster (ClusterName)."""
    here = (re.search(r"^ClusterName\s*=\s*(\S+)", open(path("scontrol_config")).read(), re.M) or [None, ""])[1]
    for line in open(path("sacctmgr_assoc")).read().splitlines():
        f = dict(zip(ASSOC_COLS, line.split("|") + [""] * len(ASSOC_COLS)))
        f["Cluster"] = f["Cluster"] or here
        if not f["User"] and not f["ParentName"] and f["Account"] != "root":
            f["ParentName"] = "root"  # an account's row names the account above it
        yield f, here


def save(job):
    tmp = path(f"job.{job['id']}.tmp")
    json.dump(job, open(tmp, "w"))
    os.replace(tmp, path(f"job.{job['id']}"))


def load(jid):
    try:
        return json.load(open(path(f"job.{jid}")))
    except (OSError, ValueError):
        return None


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def end(job, state):
    """The job ended: like Slurm, its record stays, with how it ended, for MinJobAge (squeue -t all shows it)."""
    job.update(state=state, ended=time.time())
    save(job)


def stop(proc, job):
    """Like Slurm: SIGTERM to the whole job, then SIGKILL after a grace period; meanwhile it is COMPLETING."""
    job.update(state="COMPLETING")
    save(job)
    if os.path.exists(path("linger")):  # (test) the job stays COMPLETING that long at least (a slow epilog)
        time.sleep(float(open(path("linger")).read()))
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    end = time.time() + (float(open(path("killwait")).read()) if os.path.exists(path("killwait")) else GRACE)
    while time.time() < end and proc.poll() is None:
        time.sleep(0.05)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def room(job):
    """(test) Whether the file `gpus` ("N PREFIX") leaves a GPU for this job."""
    if not os.path.exists(path("gpus")):
        return True
    n, prefix = open(path("gpus")).read().split()
    if not job["name"].startswith(prefix):
        return True
    others = [load(f[4:]) for f in os.listdir(D) if f.startswith("job.") and not f.endswith(".tmp")]
    return sum(1 for j in others if j and j["state"] in ("RUNNING", "COMPLETING") and j["name"].startswith(prefix)) < int(n)


def looked(jid):
    """Wait (at most 3 s) until the job has started or has a reason: Slurm's quick look at a new job takes a moment."""
    for _ in range(60):
        j = load(jid)
        if not j or j["state"] != "PENDING" or j["reason"] != "None":
            return
        time.sleep(0.05)


def supervise(jid):
    proc = None
    while True:
        job = load(jid)
        if job is None:
            return
        if job["state"] in ENDED:  # (test) ended by `end`
            if proc:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            return
        if os.path.exists(path(f"cancel.{jid}")):
            if proc:
                stop(proc, job)
            end(job, "CANCELLED")
            return
        if os.path.exists(path(f"preempt.{jid}")):
            os.remove(path(f"preempt.{jid}"))
            if proc:
                stop(proc, job)
                proc = None
            if not job.get("requeue", True):  # like Slurm: a job that cannot be requeued is ended
                end(job, "PREEMPTED")
                return
            job.update(state="PENDING", reason="BeginTime", node="", start="N/A", eligible=time.time() + DELAY)
            save(job)
        if job["state"] == "PENDING":
            own = job["name"].startswith("yawn-own-")  # tests: the user's own QoS still gets a GPU
            if job.get("held"):
                pass
            elif time.time() >= job["eligible"] and (own or not os.path.exists(path("busy"))) and room(job):
                proc = subprocess.Popen(["bash", job["file"]], start_new_session=True, env={**os.environ, "SLURM_JOB_ID": jid},
                                        stdout=open(path(f"out.{jid}"), "a"), stderr=subprocess.STDOUT)
                job.update(state="RUNNING", reason="None", node=job.get("on", "127.0.0.1"), start=now())
                save(job)
            elif time.time() >= job["eligible"] and job["reason"] != "Resources":  # and when Slurm expects to start it
                job.update(reason="Resources", start=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 600)))
                save(job)
        elif proc and proc.poll() is not None:
            end(job, "COMPLETED" if proc.returncode == 0 else "FAILED")  # finished on its own
            return
        time.sleep(0.2)


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "scontrol" and os.path.exists(path("scontrol_fails")):  # (test) Slurm cannot say
        sys.exit("scontrol: error: Unable to contact slurm controller (connect failure)")
    if cmd in ("sacctmgr", "sacct") and os.path.exists(path("sacctmgr_fails")):  # (test) slurmdbd does not answer
        sys.exit(f"{cmd}: error: Problem talking to the database: Connection refused")
    if cmd == "sacct" and os.path.exists(path("sacct_fails")):  # (test) slurmdbd does not answer sacct alone
        sys.exit("sacct: error: Problem talking to the database: Connection refused")
    if os.path.exists(path("refuses")) and cmd in open(path("refuses")).read().split() and any(a == "-o" or a.startswith("format=") for a in args):
        sys.exit("Unknown field 'ParentName'" if cmd == "sacctmgr" else f'{cmd}: error: Invalid field requested: "FairShare"')  # (test)
    if cmd == "sbatch":
        if os.path.exists(path("sbatch_fails")):  # (test)
            sys.exit("sbatch: error: Batch job submission failed: Socket timed out on send/recv operation")
        name = args[args.index("-J") + 1]
        if os.path.exists(path("refuse")) and any(name.startswith(p) for p in open(path("refuse")).read().split()):  # (test)
            sys.exit("sbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit)")
        qos = next((a.split("=", 1)[1] for a in args if a.startswith("--qos=")), args[args.index("--qos") + 1] if "--qos" in args else "")
        part = re.search(r"^#SBATCH\s+--partition=(\S+)", open(args[-1]).read(), re.M)  # it runs on that partition's node
        given = next((a.split("=", 1)[1] for a in args if a.startswith("--partition=")), args[args.index("-p") + 1] if "-p" in args else "")
        named = given or (part.group(1) if part else "")  # (the command line before the script, as sbatch takes it)
        nodes = re.search(r"\bNodes=(\S+)", open(path("partition." + named)).read()) if named and os.path.exists(
            path("partition." + named)) else None
        user = os.environ.get("FAKESLURM_USER") or pwd.getpwuid(os.getuid()).pw_name  # (test) FAKESLURM_USER: as someone else
        given_all = re.findall(r"^#SBATCH\s+(\S+)", open(args[-1]).read(), re.M) + args[:-1]  # the script's, then the command line's
        tres = {}  # the GPUs it asks for, as squeue shows them (tres-per-node, -job, -task, -socket)
        for a in given_all:
            k, _, v = a.partition("=")
            key = {"--gres": "node", "--gpus-per-node": "node", "--gpus": "job", "-G": "job", "--gpus-per-task": "task",
                   "--gpus-per-socket": "socket"}.get(k)
            if key and v:
                tres[key] = "gres/" + v if k == "--gres" else "gres/gpu:" + v
        acct = next((a.split("=", 1)[1] for a in args if a.startswith("--account=")), args[args.index("-A") + 1] if "-A" in args else "")
        if not acct:  # the user's default account, as Slurm takes it
            mine = [f for f, _ in assoc_rows() if f["User"] == user] if os.path.exists(path("sacctmgr_assoc")) else []
            acct = next((f["Account"] for f in mine if f["Def"].lower() == "yes"), mine[0]["Account"] if mine else "")
        jid = str(int(open(path("next")).read()) if os.path.exists(path("next")) else 1000)
        open(path("next"), "w").write(str(int(jid) + 1))
        save(dict(id=jid, name=name, file=os.path.abspath(args[-1]), state="PENDING", reason="None",  # not looked at yet
                  node="", start="N/A", eligible=time.time() + (float(open(path("pend")).read()) if os.path.exists(path("pend")) else PEND), user=user, qos=qos, partition=named, on=nodes.group(1) if nodes else "127.0.0.1",
                  requeue="--no-requeue" not in args, account=acct, tres=tres,
                  nice=next((a.split("=", 1)[1] for a in args if a.startswith("--nice=")), "0"),
                  limit=next((a.split("=", 1)[1] for a in args if a.startswith("--time=")), ""),
                  comment=next((a.split("=", 1)[1] for a in args if a.startswith("--comment=")), args[args.index("--comment") + 1] if "--comment" in args else "")))
        subprocess.Popen([sys.executable, __file__, "_supervise", jid], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=open(path(f"sup.{jid}"), "a"))
        if not os.path.exists(path("pend")):
            looked(jid)
        print(jid)
    elif cmd == "_supervise":
        supervise(args[0])
    elif cmd == "squeue":
        if os.path.exists(path("squeue_fails")):  # (test) a transient Slurm error
            sys.exit("squeue: error: Unable to contact slurm controller")
        if os.path.exists(path("squeue_slow")):  # (test) a slow controller
            time.sleep(float(open(path("squeue_slow")).read() or 0))
        name = args[args.index("-n") + 1] if "-n" in args else None
        user = args[args.index("-u") + 1] if "-u" in args else None
        fmt = args[args.index("-o") + 1] if "-o" in args else os.environ.get("SQUEUE_FORMAT")  # (as squeue: without -o, from
        long = None if fmt else os.environ["SQUEUE_FORMAT2"]  # there, else from SQUEUE_FORMAT2: "name:width<suffix>,...")
        fmt = fmt or long
        if "-o" not in args and os.path.isdir(path("squeue_args")):  # (test) what each squeue call was given, as anyone sees it
            with open(os.path.join(path("squeue_args"), f"{time.time():.6f}.{os.getpid()}"), "w") as f_:
                json.dump({"args": args, "format": fmt}, f_)

        def line(j):  # the fields asked for, as squeue fills them in
            v = {"i": j["id"], "j": j["name"], "T": j["state"], "r": j["reason"], "N": j["node"], "S": j["start"],
                 "u": j.get("user", ""), "q": j.get("qos", ""), "F": j["id"], "A": j["id"], "a": j.get("account", ""),
                 "P": j.get("partition", ""), "k": j.get("comment") or "(null)", "y": j.get("nice", "0"), "l": j.get("limit", "")}
            if long:  # (the names that have a letter, and the TRES asked for)
                names = {"jobarrayid": "i", "username": "u", "qos": "q", "partition": "P", "reason": "r", "name": "j", "state": "T"}
                t = j.get("tres") or {}
                return "".join((t.get(n[9:], "N/A") if n.startswith("tres-per-") else v[names[n]]) + suf
                               for n, suf in (re.fullmatch(r"([^:]+):0(.*)", tok).groups() for tok in long.split(","))
                               for n in [n.lower()])
            return re.sub(r"%(\w)", lambda m: v[m.group(1)], fmt)
        states = args[args.index("-t") + 1].upper().split(",") if "-t" in args else []
        every = states == ["ALL"]

        def shown(j):  # without -t all, squeue shows no job that ended; none is kept longer than MinJobAge
            if j and states and not every:
                return j["state"] in [{"PD": "PENDING", "R": "RUNNING"}.get(x, x) for x in states]
            return j and (j["state"] not in ENDED or every and time.time() - j.get("ended", time.time()) < MIN_AGE)
        if "-j" in args:  # whose job is this (the gateway, when an own job registers)
            j = load(args[args.index("-j") + 1])
            if not j or j["state"] in ENDED and time.time() - j.get("ended", time.time()) >= MIN_AGE:
                sys.exit("slurm_load_jobs error: Invalid job id specified")
            if shown(j):
                print(line(j))
            return
        for f in sorted(os.listdir(D)):
            if f.startswith("job.") and not f.endswith(".tmp"):
                j = load(f[4:])
                hidden = "-a" not in args and any("Hidden=YES" in open(path("partition." + p_)).read() for p_ in  # (squeue: a
                                                  j.get("partition", "").split(",") if p_ and os.path.exists(path("partition." + p_)))  # hidden partition's jobs need -a)
                if shown(j) and not hidden and (user is None or j.get("user") == user) and (name is None or j["name"] == name):
                    print(line(j))
    elif cmd == "scontrol" and args[-3:] == ["show", "partition", "-o"] and args[:-3] in ([], ["-a"]):  # every partition
        if os.path.exists(path("partition_fails")):  # (test) the partitions cannot be read
            sys.exit("scontrol: error: Unable to contact slurm controller (connect failure)")
        texts = [open(path(f)).read() for f in sorted(os.listdir(D)) if f.startswith("partition.")]
        sys.stdout.write("".join(t for t in texts if args[0] == "-a" or "Hidden=YES" not in t))  # (Slurm: -a shows the hidden)
    elif cmd == "scontrol" and args[:2] == ["show", "hostnames"]:
        print("\n".join(args[2].split(",")))
    elif cmd == "scontrol" and args[:2] == ["show", "job"]:  # the job's billing: billing.json maps job names to it
        j = load(args[-1])
        if not j:
            sys.exit("slurm_load_jobs error: Invalid job id specified")
        bill = json.load(open(path("billing.json"))).get(j["name"], 1) if os.path.exists(path("billing.json")) else 1
        print(f"JobId={j['id']} JobName={j['name']} JobState={j['state']} ReqTRES=cpu=1,mem=1M,node=1,billing=1"
              f" AllocTRES=cpu=1,mem=1M,node=1,billing={bill}")  # as scontrol prints it (TRES= is a step's); what was
        # requested and what is billed differ here, so that reading the wrong one shows
    elif cmd == "sshare" and "-l" not in args:  # (test) the file `sshare`: "account|user|FairShare" lines, printed as sshare prints them:
        rows = [dict(Account="root", User="", FairShare="", Partition="")]  # each account's row, then its users, by depth
        if os.path.exists(path("sshare")):  # "account|user|FairShare[|partition]"
            lines = [ln.split("|") + [""] for ln in open(path("sshare")).read().splitlines() if ln.strip()]
            for acct in dict.fromkeys(f[0] for f in lines):
                rows.append(dict(Account=" " + acct, User="", FairShare="", Partition=""))
                rows += [dict(Account="  " + acct, User=f[1], FairShare=f[2], Partition=f[3]) for f in lines if f[0] == acct]
        cols = args[args.index("-o") + 1].split(",")
        print("\n".join("|".join(r[c] for c in cols) for r in rows))
    elif cmd == "sacctmgr" and any(" " in a for a in args):  # like the real one: one condition per argument
        sys.exit(f"Unknown condition: {next(a for a in args if ' ' in a)}")
    elif cmd == "sacctmgr" and "qos" in args:  # the file holds every column (Priority 0 if left out); print those asked for
        cols = ["Name", "GraceTime", "Preempt", "PreemptMode", "UsageFactor", "PreemptExemptTime", "Priority", "GrpTRES", "GrpJobs",
                "GrpSubmit", "GrpTRESMins", "GrpTRESRunMins", "GrpWall", "MaxJobsPU", "MaxSubmitPU", "MaxJobsPA", "MaxSubmitPA",
                "MaxTRES", "MaxTRESPU", "MaxTRESPA", "Flags"]
        want = next(a for a in args if a.startswith("format=")).split("=", 1)[1].split(",")
        for line in open(path("sacctmgr_qos")).read().splitlines():
            f = dict(zip(cols, line.split("|") + [""] * len(cols)))
            f["Priority"] = f["Priority"] or "0"
            print("|".join(f[c] for c in want))
    elif cmd == "sacctmgr" and "assoc" in args:  # the file holds every column; print those asked for, of the rows asked for
        want = next(a for a in args if a.startswith("format=")).split("=", 1)[1].split(",")
        where = dict(a.split("=", 1) for a in args if "=" in a and not a.startswith("format="))
        for f, _ in assoc_rows():
            if all(f[{"user": "User", "cluster": "Cluster"}[k]] == v for k, v in where.items()):
                print("|".join(f[c] for c in want))
    elif cmd == "scontrol" and args[:2] == ["show", "assoc_mgr"] and "flags=assoc" in args:  # (test) the file assoc_mgr, else
        if os.path.exists(path("assoc_mgr")):  # a record for each association in `sshare_l`, its RawUsage as the usage
            sys.stdout.write(open(path("assoc_mgr")).read())
        elif os.path.exists(path("sshare_l")):
            rows = [ln.split("|") for ln in open(path("sshare_l")).read().splitlines() if ln.strip()]
            col = {"Account": 0, "User": 1, "RawUsage": 4, **{h: i for i, h in enumerate(rows[0])}}  # (sshare's header renamed in
            for f in rows[1:]:  # a test is not slurmctld's records changed: sshare -l's own order then)
                user, part = f[col["User"]], f[col["Partition"]] if "Partition" in col else ""
                print(f"ClusterName=c1 Account={f[col['Account']].strip()} UserName={user + '(1000)' if user else ''} Partition={part}"
                      f" Priority=0 ID=1\n    UsageRaw/Norm/Efctv={float(f[col['RawUsage']] or 0):.2f}/0.00/0.00")
    elif cmd == "scontrol" and args[:2] == ["show", "assoc_mgr"] and os.path.exists(path("assoc_mgr_users")):  # (test) another layout
        sys.stdout.write(open(path("assoc_mgr_users")).read())
    elif cmd == "scontrol" and args[:2] == ["show", "assoc_mgr"]:  # slurmctld's records: this cluster's only
        want = next((a.split("=", 1)[1].split(",") for a in args if a.startswith("users=")), None)
        first = {}
        for f, here in assoc_rows():
            if f["User"] and f["Cluster"] == here and (f["Def"] == "Yes" or f["User"] not in first):
                first[f["User"]] = f["Account"]
        shown = [(u, a) for u, a in first.items() if want is None or u in want]
        print("Current Association Manager state\n\n" + ("User Records\n" if shown else "No users currently cached in Slurm.\n"))
        for u, a in shown:
            print(f"UserName={u}(1000) DefAccount={a} DefWckey= AdminLevel=None")
    elif cmd == "sacctmgr" and "user" in args:  # each user's default account, from any cluster's rows (as slurmdbd does)
        seen = {}
        for f, _ in assoc_rows():
            if f["User"] and (f["Def"] == "Yes" or f["User"] not in seen):
                seen[f["User"]] = f["Account"]
        print("\n".join(f"{u}|{a}" for u, a in seen.items()))
    elif cmd == "scontrol" and args[:1] in (["hold"], ["release"]):
        j = load(args[1])
        j["held"] = args[0] == "hold"
        save(j)
    elif cmd in ("scontrol", "sacctmgr") and args[:1] != ["update"]:  # read-only settings, as the tests wrote them
        f = ("scontrol_config" if args[:2] == ["show", "config"] else
             "partition." + args[2] if args[:2] == ["show", "partition"] else
             "sacctmgr_" + args[args.index("show") + 1] if cmd == "sacctmgr" and "show" in args else None)
        if not f or not os.path.exists(path(f)):
            sys.exit(f"{cmd}: error: nothing set up for {' '.join(args)}")
        sys.stdout.write(open(path(f)).read())
    elif cmd == "scancel":
        open(path(f"cancel.{args[0]}"), "w").close()
    elif cmd == "preempt":
        open(path(f"preempt.{args[0]}"), "w").close()
    elif cmd == "reason":  # (test) set a pending job's reason and keep it pending: reason ID TEXT...
        j = load(args[0])
        j.update(reason=" ".join(args[1:]), eligible=time.time() + 3600)
        save(j)
    elif cmd == "release":  # (test) undo `reason` and `state`: the job may start again
        j = load(args[0])
        j.update(state="PENDING", reason="None", eligible=time.time())
        save(j)
        looked(args[0])
    elif cmd == "sprio":
        fmt = args[args.index("-o") + 1]
        for f in sorted(os.listdir(D)):
            if f.startswith("job.") and not f.endswith(".tmp"):
                j = load(f[4:])
                if j and j["state"] == "PENDING" and not j.get("held"):
                    print(re.sub(r"%(\w)", lambda m: {"i": j["id"], "S": str(j.get("site", 0))}[m.group(1)], fmt))
    elif cmd == "scontrol" and args[:1] == ["update"]:  # update JobId=A,B SiteFactor=N
        kv = dict(a.split("=", 1) for a in args[1:])
        if os.environ.get("FAKESLURM_PRIVILEGED") != "1":
            sys.exit(f"Access/permission denied for job {kv['JobId'].split(',')[0]}")
        fails = open(path("update_fails")).read().split() if os.path.exists(path("update_fails")) else []
        bad = False
        for jid in kv["JobId"].split(","):
            j = load(jid)
            if not j:
                print(f"slurm_update error: Invalid job id specified for job {jid}", file=sys.stderr)
                bad = True
            elif j["state"] in ENDED or jid in fails:
                print(f"Job has already finished for job {jid}", file=sys.stderr)
                bad = True
            else:
                j["site"] = int(kv["SiteFactor"])
                save(j)
                open(path("updates"), "a").write(f"{jid} {kv['SiteFactor']}\n")
        if bad:
            sys.exit(1)
    elif cmd == "sshare" and "-l" in args:
        if os.path.exists(path("sshare_sleep")):  # (test) a slow answer
            time.sleep(float(open(path("sshare_sleep")).read()))
        sys.stdout.write(open(path("sshare_l")).read())
    elif cmd == "sacct":
        sys.stdout.write(open(path("sacct")).read() if os.path.exists(path("sacct")) else "")
    elif cmd == "end":  # (test) end ID STATE
        end(load(args[0]), args[1])
    elif cmd == "state":  # (test) state ID STATE
        j = load(args[0])
        j.update(state=args[1], eligible=time.time() + 3600)
        save(j)
    elif cmd == "failsqueue":
        if args[0] == "on":
            open(path("squeue_fails"), "w").close()
        elif os.path.exists(path("squeue_fails")):
            os.remove(path("squeue_fails"))
    elif cmd == "slowsqueue":  # (test) slowsqueue SECONDS | slowsqueue off
        if args[0] == "off":
            if os.path.exists(path("squeue_slow")):
                os.remove(path("squeue_slow"))
        else:
            open(path("squeue_slow"), "w").write(args[0])
    elif cmd == "failsbatch":
        if args[0] == "on":
            open(path("sbatch_fails"), "w").close()
        elif os.path.exists(path("sbatch_fails")):
            os.remove(path("sbatch_fails"))
    elif cmd == "busy":
        if args[0] == "on":
            open(path("busy"), "w").close()
        elif os.path.exists(path("busy")):
            os.remove(path("busy"))
    elif cmd == "count":
        print(int(open(path("next")).read()) - 1000 if os.path.exists(path("next")) else 0)


if __name__ == "__main__":
    main()
