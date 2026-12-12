# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""What the gateway needs to know about everyone, read from Slurm in one go.

For each user: whether their own job could run in each model's partition and how Slurm would take it there (the
association of their default account in this cluster, in its lowest QoS there), and the fair-share part of their
priority; which QoS can preempt which; and the running jobs users serve a model from themselves (llm-up).

Read by the settling role (contrib/slurm-settle), which may see everything (an Operator, SlurmUser or root), and
written to a file for the gateway; or read by the gateway itself when no settling role is set up and Slurm hides
none of it from the gateway's account (PrivateData).
"""
import functools
import grp
import json
import os
import pwd
import re
import secrets
import subprocess
import time

# the QoS limits read for whether a job in a QoS can run at all (sacctmgr's names)
QOS_LIMITS = ("MaxJobsPU", "MaxSubmitPU", "MaxJobsPA", "MaxSubmitPA", "GrpJobs", "GrpSubmit", "GrpTRES", "MaxTRES", "MaxTRESPU", "MaxTRESPA")
ASSOC = ("Account", "User", "Partition", "QOS", "GrpTRES", "GrpJobs", "GrpSubmit", "MaxJobs", "MaxSubmit", "Priority", "MaxTRES",
         "ParentName")


def can_run(q, a, above=()):
    """Whether a job in a QoS with the limits `q` and of an association with the limits `a` (and its accounts above,
    `above`) can run at all: a limit of 0 jobs or 0 GPUs stops it. Of each kind, the QoS's own limit counts, and the
    association's only where the QoS sets none (acct_policy.c: e.g. the association's MaxJobs only if the QoS has
    neither MaxJobsPU nor MaxJobsPA); the Grp limits of the accounts above count as the association's (Slurm walks
    up to them), the Max limits come with the association already (sacctmgr shows them inherited)."""
    def gpus(*t):
        return [x for v in t for x in v.split(",") if x.startswith("gres/gpu=")]
    def chain(kind):  # the association's limit of this kind, and for a Grp limit those of the accounts above
        return [x.get(kind, "") for x in ([a, *above] if kind.startswith("Grp") else [a])]
    for mine, theirs in ((("MaxJobsPU", "MaxJobsPA"), "MaxJobs"), (("MaxSubmitPU", "MaxSubmitPA"), "MaxSubmit"),
                         (("GrpJobs",), "GrpJobs"), (("GrpSubmit",), "GrpSubmit")):
        set_here = [q.get(k) for k in mine if q.get(k)]
        if ("0" in set_here) if set_here else ("0" in chain(theirs)):
            return False
    for mine, theirs in ((("GrpTRES",), "GrpTRES"), (("MaxTRES",), "MaxTRES"), (("MaxTRESPU", "MaxTRESPA"), None)):
        set_here = gpus(*(q.get(k, "") for k in mine))
        if ("gres/gpu=0" in set_here) if set_here else (theirs and "gres/gpu=0" in gpus(*chain(theirs))):
            return False
    return True


REFUSED = re.compile(r"Unknown field|Invalid field requested")  # Slurm's words for a field it does not know (sacctmgr, sshare, sacct)


class Unanswered(OSError):
    """Slurm cannot be asked: a command failed without refusing a field (slurmdbd or slurmctld down, and the like)."""


def _run(args, timeout=60, env=None):
    """A Slurm command's output; Unanswered if Slurm cannot be asked, LookupError if it refuses a field (a layout not
    read), subprocess.TimeoutExpired if it does not answer in time."""
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=env)
    if r.returncode != 0:
        why = r.stderr.strip() or "exit " + str(r.returncode)
        why = why if why.startswith(args[0]) else f"{args[0]}: {why}"  # (sacctmgr does not name itself when it refuses)
        raise (LookupError if REFUSED.search(why) else Unanswered)(why)
    return r.stdout


def records(args, fmt, timeout=60, run=None):
    """squeue's records, each as its fields (`fmt`: squeue's format, fields joined by "|"), read with an end mark new at
    every call: a field anyone may write (a job's name, its comment) cannot end a record and add another with a line
    break, as nobody knows the mark. The format goes in squeue's environment (SQUEUE_FORMAT, which squeue reads when it is
    given no -o), not in its arguments, which anyone on the host can read while it runs. The last field takes what is left
    of a record (a "|" in it stays there). Fields named, not given by their letter ("tres-per-job"), go in SQUEUE_FORMAT2
    (squeue's --Format, whose names have no letter), each with "|" after it as its suffix."""
    end = "|" + secrets.token_hex(8)
    env = {k: v for k, v in os.environ.items() if k != "SQUEUE_FORMAT"}  # (squeue reads SQUEUE_FORMAT2 only without it)
    if fmt.startswith("%"):
        env["SQUEUE_FORMAT"] = fmt + end
    else:
        env["SQUEUE_FORMAT2"] = ",".join(f + ":0|" for f in fmt.split("|")[:-1]) + "," + fmt.split("|")[-1] + ":0" + end
    text = (run or _run)(args, timeout, env=env)
    n = fmt.count("|") + 1
    return [f for f in (r.split("|", n - 1) for r in text.split(end + "\n") if r) if len(f) == n]


def own_jobs(own):
    """{job id: [user, job name, comment]} of the running jobs whose name `own(name)` takes (users' own copies of a model;
    the comment is the mark llm-up gave the job, which its token is made with)."""
    out = {}
    for f in records(["squeue", "-a", "-h", "-t", "RUNNING"], "%i|%u|%j|%k", 30):
        if own(f[2]):
            out[f[0]] = [f[1], f[2], "" if f[3] == "(null)" else f[3]]
    return out


def default_accounts(text):
    """{user: default account} from `scontrol show assoc_mgr flags=users` (this cluster's, as slurmctld has it)."""
    default = dict(re.findall(r"UserName=([^\s(]+)\(\d+\) DefAccount=(\S+)", text))
    if not default and "No users currently cached" not in text:  # a layout or a flag not read (after an upgrade:
        # scontrol answers a flag it does not know with nothing, and exit 0): every user would look unknown
        raise LookupError("scontrol show assoc_mgr flags=users shows no default account: its layout is not read")
    return default


def _uid(name, getpw):
    """A group member's uid as Slurm reads it (uid.c: a user's name, or a number that is a user's uid), or None."""
    try:
        return getpw(name).pw_uid
    except KeyError:
        try:
            return pwd.getpwuid(int(name)).pw_uid if name.isascii() and name.isdigit() else None  # (uid.c: strtol, ASCII digits)
        except (KeyError, OverflowError, ValueError):  # (ValueError: more digits than int() takes, which strtol overflows)
            return None


def group_members(names, look=None):
    """The uids a partition's AllowGroups lets in, as slurmctld lists them (groups.c): for each group it names, the
    members of that group and of every group with its gid (but root), and the users whose primary group it is.
    `look`: the (getpwnam, getgrgid) to use, if not pwd's and grp's (one collect: each name looked up once)."""
    getpw = (look or (pwd.getpwnam,))[0]
    found = []
    for n in names:
        try:
            found.append(grp.getgrnam(n))
        except KeyError:  # (Slurm: "Could not find configured group")
            pass
    gids = {g.gr_gid for g in found}
    same = [x for x in grp.getgrall() if x.gr_gid in gids] if gids else []
    uids = {_uid(m, getpw) for m in {m for g in found + same for m in g.gr_mem}} - {None, 0}
    return uids | ({p.pw_uid for p in pwd.getpwall() if p.pw_gid in gids} if gids else set())


def in_groups(user, names, uids, look=None):
    """Whether Slurm lets `user` into a partition with this AllowGroups (`uids`: group_members(names)): one of the
    uids, or, if there are any, a user whose primary group is named (partition_mgr.c validate_group). `look`: as for
    group_members."""
    getpw, getgr = look or (pwd.getpwnam, grp.getgrgid)
    pw = getpw(user)
    if pw.pw_uid in uids:
        return True
    try:
        return bool(uids) and getgr(pw.pw_gid).gr_name in names
    except KeyError:
        return False


def parents(accounts):
    """{account: the account above it}, in lower case (Slurm matches account names regardless of case: assoc_mgr.c),
    from {account: (parent, ...)}."""
    return {k.lower(): (v[0] or "").lower() for k, v in accounts.items()}


def lineage(account, up):
    """The account and those above it (`up`: parents()): a partition's account lists take subaccounts too."""
    chain, account = set(), (account or "").lower()
    while account and account not in chain and len(chain) < 64:
        chain.add(account)
        account = up.get(account, "")
    return chain


def account_lists(info, known):
    """A partition's AllowAccounts and DenyAccounts (None: not set) as slurmctld holds them: in lower case, and only the
    accounts it knows (`known`, in lower case: those of any association; read_config.c: an AllowAccounts naming none it
    knows lets in everyone). With `known` None (not all associations are visible), every account named."""

    def one(key):
        v = info.get(key)
        named = None if v is None or v.upper() == "ALL" else {x.lower() for x in v.split(",") if x}
        return named if named is None or known is None else (named & known) or None
    return one("AllowAccounts"), one("DenyAccounts")


def admitted(allow, deny, chain):
    """Whether a partition's AllowAccounts / DenyAccounts (None: not set) let in a job of an account with these above it.
    Slurm looks at DenyAccounts only where there is no AllowAccounts (partition_mgr.c)."""
    return bool(allow & chain) if allow is not None else not (deny and deny & chain)


def collect(conf, partitions, own, gateway=None):
    """Everything at once. `conf`: `scontrol show config` as a dict; `partitions`: the models' partitions (None in it:
    the job script names none), or None for every partition the shared jobs of `gateway` (the gateway's account) may
    run in, and none named; `own(name)`: whether a running job of that name is a user's own copy of a model. Raises
    OSError if Slurm cannot be asked, LookupError if what it prints is not read.
    -> {"t": when, "preempts": {QoS: [the QoS it can preempt]}, "users": {user: {partition or "": job or None}},
        "fsterm": {user: PriorityWeightFairShare x FairShare}, "own": own_jobs(own)}
    where a job is {"qos", "factor" (the QoS's UsageFactor), "static" (the QoS and association terms of the priority)},
    or None if the user's job could not run there."""
    c = {k.lower(): v for k, v in conf.items()}
    where = ["where", f"cluster={c['clustername']}"] if c.get("clustername") else []
    weight_assoc, flags = float(c.get("priorityweightassoc", "0") or 0), c.get("priorityflags", "").upper()
    weight_qos, weight_fs = float(c.get("priorityweightqos", "0") or 0), float(c.get("priorityweightfairshare", "0") or 0)
    default = default_accounts(_run(["scontrol", "show", "assoc_mgr", "flags=users"], 30))
    rows = [dict(zip(ASSOC, (ln.split("|") + [""] * len(ASSOC))[:len(ASSOC)]))
            for ln in _run(["sacctmgr", "-n", "-P", "show", "assoc"] + where + ["format=" + ",".join(ASSOC)]).splitlines()]
    qos = {}
    for line in _run(["sacctmgr", "-n", "-P", "show", "qos", "format=Name,Preempt,UsageFactor,Priority," + ",".join(QOS_LIMITS)], 30).splitlines():
        f = line.split("|")
        if len(f) >= 4 and f[0]:
            qos[f[0]] = (set(filter(None, f[1].split(","))), float(f[2] or 1), float(f[3] or 0), dict(zip(QOS_LIMITS, f[4:])))
    parts = {}
    for line in _run(["scontrol", "show", "partition", "-o"], 30).splitlines():
        info = dict(re.findall(r"(\S+?)=(.*?)(?= \S+=|$)", line))  # (a value may hold a blank: a group's name)
        if info.get("PartitionName"):
            parts[info["PartitionName"]] = info
    shares = {}
    for line in _run(["sshare", "-a", "-h", "-P", "-o", "Account,User,Partition,FairShare"]).splitlines():
        f = line.split("|")  # a user's row: the account (indented by its depth), the user, a partition, the factor
        if len(f) == 4 and f[1].strip() and not f[2].strip():  # (an association for one partition is not the job's)
            try:
                shares[(f[1].strip(), f[0].strip())] = weight_fs * float(f[3])
            except ValueError:
                pass
    accounts = {r["Account"]: (r["ParentName"], {k: r[k] for k in ("GrpJobs", "GrpSubmit", "GrpTRES")})
                for r in rows if r["Account"] and not r["User"]}
    index = {}
    for r in rows:
        if r["User"] and not r["Partition"]:
            index.setdefault((r["Account"], r["User"]), r)
    top = None  # the highest association priority in the cluster: Slurm divides by it
    if weight_assoc and not re.search(r"NO_NORMAL_(ASSOC|ALL)", flags):
        top = max([float(r["Priority"]) for r in rows if r["Priority"]] + [0.0])
    qtop = max((v[2] for v in qos.values()), default=0.0)
    none = (set(), 1.0, 0.0, {})
    groups_of, look = {}, (functools.lru_cache(None)(pwd.getpwnam), functools.lru_cache(None)(grp.getgrgid))  # (once per name, per gid)
    known, parent_of = {r["Account"].lower() for r in rows}, parents(accounts)
    part_accounts = {}  # (once per partition)

    def job(user, p):
        acct = default.get(user)
        r = index.get((acct, user))  # the default account, all partitions
        if r is None:
            return None
        info = parts.get(p, {}) if p else next((i for i in parts.values() if i.get("Default") == "YES"), {})  # (none named: the default)

        def listed(key, case=str.lower):  # None = everyone. (QoS names as Slurm matches them, regardless of case)
            v = info.get(key)
            return None if v is None or v.upper() == "ALL" else {case(x) for x in v.split(",") if x}
        if p not in part_accounts:
            part_accounts[p] = account_lists(info, known)
        allow_acc, deny_acc = part_accounts[p]
        allow_qos, deny_qos, groups = listed("AllowQos"), listed("DenyQos"), listed("AllowGroups", str)
        if groups is not None:
            if p not in groups_of:  # once per partition
                groups_of[p] = group_members(groups, look)
            try:
                if not in_groups(user, groups, groups_of[p], look):
                    return None
            except (KeyError, OSError):
                return None
        if not admitted(allow_acc, deny_acc, lineage(acct, parent_of)):
            return None
        usable = {o for o in r["QOS"].split(",") if o}
        if allow_qos is not None:  # (DenyQos counts only where there is no AllowQos, as with the accounts)
            usable = {o for o in usable if o.lower() in allow_qos}
        else:
            usable = {o for o in usable if o.lower() not in (deny_qos or set())}
        above, up = [], accounts.get(acct, ("", {}))
        while up[1] and len(above) < 64:  # the accounts above the user's association, to the root
            above.append(up[1])
            up = accounts.get(up[0], ("", {}))
        alim = {k: r[k] for k in ("GrpTRES", "GrpJobs", "GrpSubmit", "MaxJobs", "MaxSubmit", "MaxTRES")}
        usable = {o for o in usable if can_run(qos.get(o, none)[3], alim, above)}  # a QoS whose job cannot run is no choice
        if not usable:
            return None
        # the lowest QoS there: the one the others among theirs can preempt, then the lowest priority, the cheapest
        lowest = max(usable, key=lambda o: (sum(o in qos.get(x, none)[0] for x in usable - {o}), -qos.get(o, none)[2],
                                            -qos.get(o, none)[1], o))
        uf, qprio = qos.get(lowest, none)[1:3]
        if not re.search(r"NO_NORMAL_(QOS|ALL)", flags):  # divided by the highest one unless told not to
            qprio = qprio / qtop if qtop else 0.0
        aprio = float(r["Priority"] or 0)
        if top is not None:
            aprio = aprio / top if top else 0.0
        return {"qos": lowest, "factor": uf, "static": weight_qos * qprio + weight_assoc * aprio}

    if partitions is not None:
        where = set(partitions)
    else:  # the partitions the gateway's QoS is let into, where its user has exactly one QoS (else all)
        theirs = {q for r in rows if r["User"] == gateway for q in r["QOS"].split(",") if q}
        y = next(iter(theirs)) if len(theirs) == 1 else None

        def lets_in(info):  # (QoS names regardless of case)
            if info.get("DenyQos"):
                return y.lower() not in info["DenyQos"].lower().split(",")
            allow = info.get("AllowQos", "ALL")
            return allow.upper() == "ALL" or y.lower() in allow.lower().split(",")
        where = {p for p, info in parts.items() if y is None or lets_in(info)} | {None}
    return {"t": time.time(), "preempts": {n: sorted(v[0]) for n, v in qos.items()},
            "users": {u: {p or "": job(u, p) for p in where} for u in sorted(default)},
            "fsterm": {u: shares[(u, a)] for u, a in default.items() if (u, a) in shares},
            "own": own_jobs(own)}


def write(path, facts):
    """Write the facts where the gateway reads them, all at once (readable by the owner and the group)."""
    tmp = f"{path}.tmp{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640)
    os.fchmod(fd, 0o640)  # whatever the umask of the schedule that runs it
    with os.fdopen(fd, "w") as f:
        json.dump(facts, f)
    os.replace(tmp, path)


def read(path):
    """The facts a settling role wrote, or OSError/ValueError."""
    with open(path) as f:
        d = json.load(f)
    if not isinstance(d, dict) or not all(isinstance(d.get(k), dict) for k in ("preempts", "users", "fsterm", "own")):
        raise ValueError("not the form the settling role writes")
    return d


def lowest_qos(facts, partition):
    """The QoS that are some user's lowest in `partition` ("" for the default one), from the facts: the QoS a shared
    request is numbered by. Slurm compares two jobs' QoS directly, so only these are ever compared."""
    users = (facts or {}).get("users") or {}
    return {j["qos"] for u in users.values() if isinstance(u, dict) for j in [u.get(partition or "")]
            if isinstance(j, dict) and j.get("qos")}


def heights(preempts, among):
    """{QoS: how many of `among` lie below it in the longest chain of "can preempt" that stays within `among`} for the
    QoS of `among`. A site may write only the next one down (high -> normal -> low), and high is still first; a QoS that
    is nobody's lowest is not a step (Slurm never compares with it). A loop of "can preempt" is cut where it closes."""
    memo = {}

    def h(q, path):
        if q not in memo:
            memo[q] = max((1 + h(p, path | {q}) for p in preempts.get(q, ()) if p in among and p != q and p not in path), default=0)
        return memo[q]
    for q in sorted(among):
        h(q, frozenset())
    return memo
