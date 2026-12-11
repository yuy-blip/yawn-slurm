# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: GPL-2.0-or-later
"""settle: charge shared-service use to Slurm fair-share without touching Slurm's usage numbers.

Slurm adds usage only to the owner of a running job. A shared model job serves many people, so their use never
reaches their fair-share factor. But usage matters only when it turns into the fair-share term of a job's priority:
    priority = ... + PriorityWeightFairshare * F(usage) + SiteFactor + ...
settle.py computes, outside Slurm, F with the service use added (F') and hands the difference to Slurm as SiteFactor:
    SiteFactor(user) = round(PriorityWeightFairshare * (F'(user) - F(user)))
The job's priority is then what it would be if the service use had been ordinary job usage.
Adding use to one person also moves the people they fall behind up, so the table covers every user.

F is Slurm's Fair Tree (the default). The computation follows Slurm 26.05.1,
src/plugins/priority/multifactor/fair_tree.c (Copyright (C) 2014 Brigham Young University,
GPL-2.0-or-later); this file is under the same license.

  python3 settle.py check
      read sshare and slurmctld's records as a run does, recompute FairShare and compare with Slurm's own (read-only;
      prints counts only, no names)
  python3 settle.py run --usage USAGE_JSON --facts FACTS_JSON --state STATE_JSON [--stage observe|write] [--values VALUES_JSON]
                        [--table TABLE]
      the settling role, on a schedule (cron). At its observe stage (the default) it writes nothing into Slurm: it reads
      what a run reads, as any user who may see everyone's usage and jobs can (PrivateData), and writes the values it
      would write, with the number of waiting jobs each would change, to VALUES_JSON (by default values.json beside the
      state) and to its standard output; the gateway then sends no request to the shared models, whose use would count in
      nobody's priority. At its write stage, run by an account of the site's that may update jobs (an Administrator or
      Operator, SlurmUser, root), it writes the SiteFactor of each waiting job Slurm gives a priority (scontrol update:
      only where it changes, and only over 0 or a value it wrote itself). Both write the facts the gateway reads ("facts"
      in its config), with the stage and how this run went. The use in the
      gateway's usage file (USAGE_JSON) is decayed to now as Slurm decays usage. If the fair-share is not reproduced,
      it leaves the values as they are until Slurm's next priority cycle. If that lasts longer than two cycles, what
      Slurm prints is not read, PriorityFlags has INCR_ONLY, the usage file is unreadable or not a regular file, or the
      use booked exceeds what the gateway's own jobs could have used (sacct), it writes nothing, sets the values it
      wrote back to 0, and exits with 1. If Slurm cannot be asked at all (slurmdbd down), it stops, leaves the values
      as they are, writes into the facts only the users' own jobs (from slurmctld), and exits with 1. With --table (at
      the write stage) it also writes the values for job_submit.lua, which gives a new job its value at once
  python3 settle.py reset --state STATE_JSON [--table TABLE]
      sets the SiteFactor it wrote back to 0 (before removing it)
"""
import fcntl
import json
import math
import os
import pwd
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", ".."))  # (run from the source tree)
from yawn_slurm import facts as factsmod  # noqa: E402
from yawn_slurm.slurmcheck import seconds  # noqa: E402

NO_VAL = float(0xfffffffe)  # Slurm's NO_VAL, the level_fs of an account with Fairshare=parent and where a level starts


class Assoc:
    def __init__(self, account, user, shares_raw, raw, reported=None, use_parent=False, partition=""):
        self.account, self.user, self.partition = account, user, partition
        self.shares_raw, self.raw, self.reported, self.use_parent = shares_raw, raw, reported, use_parent
        self.parent, self.children = None, []  # as sshare shows them
        self.fs_parent, self.siblings_of = None, []  # as Fair Tree has them (see parse_sshare)
        self.shares_norm = 0.0
        self.level_fs = self.fs = None


def assoc_usage(text):
    """{(account, user or "", partition or ""): usage} from `scontrol show assoc_mgr flags=assoc` (slurmctld's records,
    two decimals: info_assoc_mgr.c)."""
    out, key = {}, None
    for line in text.splitlines():
        m = re.search(r"\bAccount=(\S*) UserName=(\S*) Partition=(\S*)", line)
        if m:
            key = (m.group(1), m.group(2).split("(")[0], m.group(3))
            continue
        m = re.search(r"UsageRaw/Norm/Efctv=([0-9.]+)/", line)
        if m and key:
            out[key] = float(m.group(1))
            key = None
    return out


def parse_sshare(text, exact=None, snapshot=False):
    """`sshare -a -l -m -P` (with header; -m adds the Partition column: an association for one partition is a user of its
    own in Fair Tree). Depth = leading spaces of the Account column. Returns the root. `exact`: what assoc_usage() read;
    `snapshot`: the usage from LevelFS wherever it is printed (see below)."""
    lines = [l for l in text.splitlines() if l.strip()]
    head = [h.strip() for h in lines[0].split("|")]
    col = {h: i for i, h in enumerate(head)}
    root, stack, rows = None, [], []  # stack of (indent, account assoc)
    for line in lines[1:]:
        f = line.split("|")
        acct_raw = f[col["Account"]]
        indent, account, user = len(acct_raw) - len(acct_raw.lstrip(" ")), acct_raw.strip(), f[col["User"]].strip()
        rs = f[col["RawShares"]].strip()

        def num(name):
            try:
                return float(f[col[name]])
            except (ValueError, KeyError):
                return 0.0
        if not (rs.isdigit() or rs in ("", "parent")):
            raise ValueError(f"sshare's RawShares {rs!r} is not read")
        a = Assoc(account, user or None, int(rs) if rs.isdigit() else 0, num("RawUsage"),
                  num("FairShare") if user else None, use_parent=(rs == "parent"),
                  partition=f[col["Partition"]].strip() if "Partition" in col and col["Partition"] < len(f) else "")
        lfs = f[col["LevelFS"]].strip() if "LevelFS" in col and col["LevelFS"] < len(f) else ""
        a.lfs = math.inf if lfs.lower() == "inf" else (float(lfs) if re.fullmatch(r"[0-9.]+", lfs) else None)
        while stack and stack[-1][0] >= indent:  # parent = nearest account row above with a smaller indent
            stack.pop()
        if not stack:
            if root is None and not user:
                root = a
                stack.append((indent, a))
                continue
            raise ValueError("sshare output does not start with the root account")
        a.parent = stack[-1][1]
        a.parent.children.append(a)
        if not user:
            stack.append((indent, a))
        # Fair Tree's tree is sshare's but where an account has Fairshare=parent: the children of such an account are put
        # with the children of its nearest ancestor that has not (assoc_mgr.c: fs_assoc_ptr, children_list, in sshare's
        # order), are compared with them, and their usage with that ancestor's (fair_tree.c)
        p = a.parent
        while p.use_parent and p.parent:
            p = p.parent
        a.fs_parent = p
        p.siblings_of.append(a)
        rows.append(a)
    if root is None:
        raise ValueError("sshare printed no associations")
    for p in [root] + rows:  # shares: RawShares over the RawShares of those it is put with (assoc_mgr.c: level_shares; the
        level = sum(c.shares_raw for c in p.siblings_of)  # printed NormShares has only six decimals). (Fairshare=parent:
        for c in p.siblings_of:  # RawShares 0, and no shares of its own here)
            c.shares_norm = c.shares_raw / level if level else 0.0
    # sshare prints RawUsage cut to a whole number, while Slurm compares the exact usage (fair_tree.c), which decays but
    # never reaches 0: someone whose usage has decayed below 1 ranks below someone with none. Of what else is printed,
    # each association's usage is taken from the finest: slurmctld's own record with two decimals (absolute 0.005), or
    # LevelFS = shares / (usage / the usage of the one it is put with) with six decimals (relative 5e-7 / LevelFS: the
    # finer for a small usage), else RawUsage. But the record and RawUsage are the usage of now, while FairShare and
    # LevelFS are of Slurm's last priority cycle (fair_tree.c runs every PriorityCalcPeriod): with `snapshot`, LevelFS
    # is taken wherever it is printed, the usage of that same cycle.
    exact = exact or {}
    root.raw = exact.get((root.account, "", ""), root.raw)
    todo = [root]
    while todo:
        p = todo.pop(0)  # (from the root down: each association is among the siblings_of one before it)
        for c in p.siblings_of:
            have = exact.get((c.account, c.user or "", c.partition))
            if have is not None:
                c.raw = have
            if getattr(c, "lfs", None) is not None and not c.use_parent and c.shares_norm > 0 and p.raw > 0:
                if c.lfs == math.inf:
                    c.raw = 0.0
                elif c.lfs > 0:
                    by_lfs = c.shares_norm * p.raw / c.lfs
                    if snapshot or by_lfs * 5e-7 / c.lfs < (0.005 if have is not None else 0.5):
                        c.raw = by_lfs
        todo += p.children
        if snapshot:  # siblings whose LevelFS prints alike, but Slurm tells apart: Slurm orders them by usage / shares, of
            alike = {}  # its cycle; those that did not run since decayed alike, so the order of their records / RawShares
            for c in p.siblings_of:  # now is that order
                if getattr(c, "lfs", None) not in (None, math.inf) and c.lfs > 0 and not c.use_parent and c.shares_raw:
                    alike.setdefault(c.lfs, []).append(c)
            for same in alike.values():
                recs = [exact.get((c.account, c.user or "", c.partition)) for c in same]
                if len(same) > 1 and None not in recs:
                    keys = [r / c.shares_raw for c, r in zip(same, recs)]
                    order = sorted(set(keys))
                    for c, k in zip(same, keys):
                        c.raw *= 1 + order.index(k) * 1e-12
    seen = set()
    for u in users(root):  # (a Partition column missing or renamed would show one association twice)
        if (u.account, u.user, u.partition) in seen:  # (which one goes to this run's output alone: the reason is shown to all)
            print(f"settle: sshare shows the association {u.account}/{u.user} twice", file=sys.stderr)
            raise ValueError("sshare shows an association twice: its Partition column is missing or renamed")
        seen.add((u.account, u.user, u.partition))
    return root


def readings():
    """sshare's text and slurmctld's records, as a run and check read them."""
    text = _run(["sshare", "-a", "-l", "-m", "-P"])
    exact = assoc_usage(_run(["scontrol", "show", "assoc_mgr", "flags=assoc"]))
    if not exact:  # (there is always the root's): a layout not read, after an upgrade
        raise LookupError("scontrol show assoc_mgr shows no association records: its layout is not read")
    return text, exact


def reproducing(text, exact):
    """The root of the first reading of `sshare -a -l -m -P` (with slurmctld's records `exact`, then of LevelFS alone) whose
    Fair Tree gives the FairShare Slurm printed, else None."""
    for reading in (dict(exact=exact), dict(exact=exact, snapshot=True)):
        root = parse_sshare(text, **reading)
        fair_tree(root)
        if all(abs(u.fs - u.reported) <= 2e-6 for u in users(root) if u.reported is not None):
            return root
    return None


def users(root):
    out, todo = [], [root]
    while todo:
        a = todo.pop()
        if a.user:
            out.append(a)
        todo += reversed(a.children)  # in sshare's order
    return out


def fair_tree(root, extra=None, default_account=None):
    """Set .fs on every user assoc. extra: {user: usage to add} (added to the user and every ancestor, like a job),
    to the association of the user's default account (as a job submitted without --account), else their first one in
    sshare's order (the gateway orders waiting requests by that same association)."""
    us = users(root)
    add = {}
    for u in us:
        x = (extra or {}).get(u.user, 0.0) if not u.partition else 0.0  # (the shared model's partition has none of its own)
        if x and default_account and default_account.get(u.user) not in (None, u.account) and \
                any(v.user == u.user and v.account == default_account[u.user] and not v.partition for v in us):
            continue
        if x and u.user not in add:
            add[u.user] = True
            a = u
            while a:
                a._raw = getattr(a, "_raw", a.raw) + x
                a = a.parent
    raw = lambda a: getattr(a, "_raw", a.raw)  # noqa: E731
    n = len(us)
    state = {"rank": n, "rnt": n}

    def level_fs(a):
        if a.use_parent:
            return math.inf if a.user else NO_VAL  # an account with Fairshare=parent: no children of its own here
        if a.shares_norm == 0:
            return 0.0
        pr = raw(a.fs_parent) if a.fs_parent else 0.0
        u = raw(a) / pr if pr else 0.0
        return math.inf if u == 0 else a.shares_norm / u

    def calc(siblings, account_tied):
        for a in siblings:
            a.level_fs = level_fs(a)
        prev = NO_VAL
        for i, a in enumerate(sorted(siblings, key=lambda a: (-a.level_fs, 0 if a.user else 1))):
            tied = account_tied if i == 0 and account_tied else (prev == a.level_fs)
            if a.user:
                if not tied:
                    state["rank"] = state["rnt"]
                a.fs = state["rank"] / n
                state["rnt"] -= 1
            elif a.siblings_of:  # an account: its own children, the next tied account starting tied. (Slurm's comment and
                calc(list(a.siblings_of), tied)  # documentation merge tied accounts; _count_tied_accounts stops at an account)
            prev = a.level_fs

    calc(list(root.siblings_of), False)
    todo = [root]
    while todo:  # drop the temporary usage
        a = todo.pop()
        a.__dict__.pop("_raw", None)
        todo += a.children
    return {(0, u.account, u.user, u.partition): u.fs for u in us}


def table(root, ledger, weight, default_account=None):
    base = dict(fair_tree(root))
    new = fair_tree(root, ledger, default_account)
    out = {}
    for k, f0 in base.items():  # one line per association: a user in two accounts has two fair-share values
        d = int(round(weight * (new[k] - f0)))
        if d:
            out[(k[2], k[1]) if not k[3] else (k[2], k[1], k[3])] = d  # (user, account[, partition of its own])
    return out


def _run(args, timeout=120, env=None):
    return factsmod._run(args, timeout, env)  # (Slurm not answering and Slurm refusing a field told apart, as for the facts)


def read_usage(path, halflife):
    """The gateway's usage.json: a regular file, not followed through a link, not too big. Its use is decayed from when
    it was written to now, as Slurm decays usage (what a user owes does not go away while the gateway is down).
    -> ({user: decayed billed seconds}, the account that wrote it, when it was written)."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        st = os.fstat(fd)
        if not (st.st_mode & 0o170000 == 0o100000) or st.st_size > 64 * 2 ** 20:
            raise ValueError(f"{path} is not a regular file of the gateway's size")
        d = json.loads(os.read(fd, st.st_size + 1).decode())
    finally:
        os.close(fd)
    usage = d.get("usage") if isinstance(d, dict) else None
    if not isinstance(usage, dict) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
                                              for v in usage.values()) or not isinstance(d.get("t"), (int, float)):
        raise ValueError(f"{path} is not the form the gateway writes")
    k = (1 - 0.693 / halflife) ** max(0.0, time.time() - d["t"])  # (Slurm's decay; a run stops on a half-life of 0)
    return {u: v * k for u, v in usage.items()}, pwd.getpwuid(st.st_uid).pw_name, d["t"]


def booked_cap(owner, halflife, factor):
    """The most use the gateway's own jobs could have booked: each job's billing x its run, decayed as Slurm decays
    usage (sacct), times the highest UsageFactor a user's QoS has."""
    start = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 10 * halflife))
    total, now = 0.0, time.time()
    for line in _run(["sacct", "-X", "-n", "-P", "-u", owner, "-S", start, "-o", "JobID,Start,End,AllocTRES"]).splitlines():
        f = line.split("|")
        bill = re.search(r"\bbilling=([0-9.]+)", f[3]) if len(f) == 4 else None
        if not bill or f[1] in ("", "Unknown", "None"):
            continue
        t0 = time.mktime(time.strptime(f[1], "%Y-%m-%dT%H:%M:%S"))
        t1 = now if f[2] in ("", "Unknown", "None") else time.mktime(time.strptime(f[2], "%Y-%m-%dT%H:%M:%S"))
        k = -math.log(1 - 0.693 / halflife)  # the integral of billing x (1 - 0.693/halflife) ** (now - t)
        total += float(bill.group(1)) * (math.exp(-k * (now - t1)) - math.exp(-k * (now - t0))) / k
    return total * max(factor, 1.0)


def site_factors():
    """-> ({job id (an array's base id): (user, account, SiteFactor now, partition)} of the waiting jobs Slurm gives a
    priority now, {id: (user, account)} of the jobs not ended). Slurm lists in sprio only the jobs it gives a priority:
    not those held or waiting for a begin time (priority_multifactor.c), whose SiteFactor cannot be read then and does
    not matter yet. sprio names a job of an array by its own id (%A in squeue), and SiteFactor is written to the base."""
    pending, part_of, base_of, listed = {}, {}, {}, {}
    for f in factsmod.records(["squeue", "-a", "-h", "-t", "PENDING"], "%A|%F|%u|%a|%P", 120, _run):  # (records: factsmod)
        base_of[f[0]] = f[1]
        pending.setdefault(f[1], (f[2], f[3]))
        part_of.setdefault(f[1], f[4].split(",")[0])
    alive = {}
    for f in factsmod.records(["squeue", "-a", "-h"], "%F|%u|%a", 120, _run):
        alive.setdefault(f[0], (f[1], f[2]))
    for line in _run(["sprio", "-h", "-o", "%i|%S"]).splitlines():
        f = line.split("|")
        base = base_of.get(f[0].strip()) if len(f) == 2 else None
        if base:
            try:
                listed[base] = (*pending[base], int(float(f[1])), part_of[base])
            except ValueError:
                pass
    return listed, {**alive, **pending}


ENDED = re.compile(r"already finished|Invalid job id")  # Slurm's words for a job that ended between reading and writing


def write_factors(want, state, unlisted_too=False, table=None, of_partition=(), plan=None):
    """Set each waiting job's SiteFactor to want[(user, account)] where it differs, only over 0 or a value this role may
    have written (state[job]); jobs of nobody in `want` go back to 0 where they hold such a value. A job Slurm gives no
    priority now (held, waiting for a begin time or a dependency, or running: a requeued job keeps its id) is left as
    it is, or with `unlisted_too` (reset) set back to 0. A write that may have failed counts the old value and the new
    as this role's until the next run reads which one Slurm has. With job_submit.lua (`table`: {(user, account): the
    values of the last two tables}), a job this role has not seen before may hold what the script gave it when it was
    submitted: those values become its own then, and every job not ended is remembered as seen. A job in a partition its
    user has an association for alone (`of_partition`: {(user, account, partition)}) gets that association's value.
    With `plan` (a dict), nothing is written: plan[value] gets the jobs that would be set to it.
    -> (the new state, the errors, the number of waiting jobs left alone because their SiteFactor is the site's own)."""
    listed, alive = site_factors()
    new, by_value, errors, site_own = {}, {}, [], 0

    def ours(job, who):
        if job in state:
            return list(state[job])
        if table is None:
            return []
        # first seen: what the script could have given it, for any account of its user (its owner may have moved it to
        # another account since: job_mgr.c lets the owner change a waiting job's account)
        return sorted({v for (u, _), vs in table.items() if u == who[0] for v in vs})

    def keep(job, values):
        if values or table is not None:
            new[job] = values
    for job in sorted(set(alive) - set(listed)):
        mine = ours(job, alive[job])
        keep(job, mine)
        if unlisted_too and [v for v in mine if v]:
            by_value.setdefault(0, []).append(job)
    for job, (user, acct, now, part) in listed.items():
        mine = ours(job, (user, acct))
        if now and now not in mine:  # the site's own value (a job_submit plugin, an administrator): left alone
            site_own += 1
            keep(job, [])  # (none of what it holds is this role's: not even what a table could have given it)
            continue
        value = want.get((user, acct, part), 0) if (user, acct, part) in of_partition else want.get((user, acct), 0)
        if value != now:
            by_value.setdefault(value, []).append(job)
        keep(job, [now] if now else [])
    if plan is not None:
        plan.update(by_value)
        return state, errors, site_own
    for value, ids in by_value.items():
        for i in range(0, len(ids), 200):
            part, sure = ids[i:i + 200], True
            try:
                _run(["scontrol", "update", "JobId=" + ",".join(part), f"SiteFactor={value}"])
            except (OSError, subprocess.SubprocessError) as e:
                sure = False  # scontrol writes each job on its own and says which failed; some may be written
                lines = [ln for ln in str(e).splitlines() if ln.strip()]
                if not lines or not all(ENDED.search(ln) for ln in lines):
                    errors.append(lines[0] if lines else str(e))
            for job in part:
                maybe = sorted(((set(new.get(job, [])) | {value}) if not sure else {value}) - {0})
                if maybe or table is not None:
                    new[job] = maybe
                else:
                    new.pop(job, None)
    return new, errors, site_own


def _lock(state_path):
    fd = os.open(state_path + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    os.fchmod(fd, 0o600)  # nobody else may hold it (a lock held elsewhere would keep every run idle)
    lock = os.fdopen(fd, "r+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one run at a time: one that finds another going leaves it be
    except BlockingIOError:
        print("settle: an earlier run is still going; this one does nothing")
        sys.exit(0)
    return lock


def _load_state(path):
    try:
        d = json.load(open(path))
    except FileNotFoundError:
        d = {}
    except (OSError, ValueError) as e:  # going on without it would take its own values for the site's, for good
        raise OSError(f"cannot read its state {path}: {e}")
    d = d if isinstance(d, dict) else {}
    return {"jobs": d.get("jobs") if isinstance(d.get("jobs"), dict) else {}, "tables": d.get("tables") or [],
            "unreproduced_since": d.get("unreproduced_since"), "fsterm_added": d.get("fsterm_added") or {},
            "read_t": d.get("read_t")}


def _table_values(tables):
    out = {}
    for t in tables:
        for k, v in t.items():
            u, _, a = k.partition(" ")
            out.setdefault((u, a), []).append(v)
    return out


def _write(path, text, mode):
    tmp = f"{path}.tmp{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    os.fchmod(fd, mode)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def own_only(path, e):
    """When Slurm does not answer all of it (slurmdbd down), the users' own jobs alone, from slurmctld, into the facts
    written before: an own job started meanwhile serves its user, who pays for it, instead of their requests going to
    the shared job. The rest, and when it was read, stay as they were (the gateway still says they are old)."""
    try:
        facts = factsmod.read(path)
        facts["own"] = factsmod.own_jobs(lambda name: name.startswith("yawn-own-"))
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return
    facts["settled"] = dict(facts.get("settled") or {}, why=f"Slurm did not answer ({e}); the values it wrote are left as they"
                            " are, and only users' own jobs were read again", waiting=False)
    factsmod.write(path, facts)


def settle_run(args):
    opt = {k: args[args.index(k) + 1] for k in ("--usage", "--facts", "--state", "--table", "--stage", "--values") if k in args}
    stage = opt.get("--stage", "observe")
    if stage not in ("observe", "write"):
        sys.exit(f"settle: --stage is observe or write, not {stage!r}")
    if stage == "observe" and "--table" in opt:
        sys.exit("settle: --table is for the write stage (job_submit.lua would give its values to new jobs)")
    lock = _lock(opt["--state"])  # noqa: F841 (held until the run ends)
    state = _load_state(opt["--state"])
    t0, last = time.time(), state.get("read_t") or 0  # (when a run last read the fair-share: in the state it wrote)
    conf = {k.strip(): v.strip() for k, sep, v in (ln.partition("=") for ln in _run(["scontrol", "show", "config"]).splitlines()) if sep}
    try:  # the gateway's account: the partitions its shared jobs may run in are the ones the facts need
        gateway = pwd.getpwuid(os.lstat(opt["--usage"]).st_uid).pw_name
    except (OSError, KeyError):
        gateway = None
    weight = float(next((v for k, v in conf.items() if k.lower() == "priorityweightfairshare"), "0") or 0)
    hl = seconds(conf.get("PriorityDecayHalfLife", "7-00:00:00"))
    why, want, default, usage_t, root, waiting, facts = None, {}, {}, None, None, None, None

    try:
        facts = factsmod.collect(conf, None, lambda name: name.startswith("yawn-own-"), gateway)
        if not hl:  # usage that does not decay: the use the gateway's jobs could have booked has no bound in time
            raise ValueError("PriorityDecayHalfLife is 0 (usage does not decay): not handled")
        if "INCR_ONLY" in next((v for k, v in conf.items() if k.lower() == "priorityflags"), "").upper():
            raise ValueError("PriorityFlags=INCR_ONLY: Slurm then never lowers a waiting job's priority for its user's own use,"
                             " while a SiteFactor lowers it at once: not handled")
        usage, owner, usage_t = read_usage(opt["--usage"], hl)
        root = reproducing(*readings())  # the reading of the usage that gives the FairShare Slurm shows now, if one does
        state["read_t"] = time.time()  # (kept by a run that writes its state: one that stops on Slurm writes none)
        if root is None:  # (in between Slurm's priority cycles this passes; for longer, something changed)
            window = 2 * (seconds(conf.get("PriorityCalcPeriod", "00:05:00")) or 300) + 60
            since = (state.get("unreproduced_since") if t0 - last < window else None) or time.time()  # (the runs before
            # this one saw nothing for longer than that: they stopped, or read nothing; counted afresh)
            state["unreproduced_since"] = since
            if time.time() - since < window:
                waiting = f"Slurm's fair-share is not reproduced since {time.strftime('%H:%M:%S', time.localtime(since))}; the" \
                          " values are left as they are until Slurm's next priority cycle"
                raise ValueError(waiting)
            raise ValueError("the fair-share Slurm computes is not reproduced (settle.py check): a version or a setting changed")
        state["unreproduced_since"] = None
        factor = max([j["factor"] for per in facts["users"].values() for j in per.values() if j] + [1.0])
        cap = booked_cap(owner, hl, factor)
        if sum(usage.values()) > cap * 1.05 + 1.0:
            raise ValueError(f"the use booked ({sum(usage.values()):.0f}) exceeds what {owner}'s jobs could have used ({cap:.0f})")
        default = factsmod.default_accounts(_run(["scontrol", "show", "assoc_mgr", "flags=users"]))
        want = table(root, usage, weight, default)
        over = max(want.items(), key=lambda kv: abs(kv[1]), default=None)
        if over and abs(over[1]) > weight:  # a fair-share factor lies in 0..1: its term never moves more than the weight
            want = {}  # (who and how much go to this run's output alone: the reason in the facts is shown to every user)
            print(f"settle: the SiteFactor for {' in '.join(over[0][:2])} would be {over[1]}", file=sys.stderr)
            raise ValueError(f"a SiteFactor it computed would be larger than PriorityWeightFairshare ({weight:g}), which no"
                             " change in fair-share can be: not written")
    except (OSError, ValueError, LookupError, subprocess.SubprocessError) as e:  # (LookupError: a layout not read)
        if isinstance(e, (factsmod.Unanswered, subprocess.SubprocessError)):  # Slurm not answering (slurmdbd down): stop,
            own_only(opt["--facts"], e)  # keep the values (Slurm goes on ordering the jobs by them)
            raise
        why = str(e)
        waiting = why if why.startswith("Slurm's fair-share is not reproduced since") else None
    if facts is None:  # (what Slurm printed not read) the facts read before, to record this run: without what the values
        try:  # added, as they go back to 0
            before = factsmod.read(opt["--facts"])
            for u, d in (state.get("fsterm_added") or {}).items():
                if u in before["fsterm"]:
                    before["fsterm"][u] -= d
            facts = before
        except (OSError, ValueError, TypeError):
            pass
    added = {}
    for key, d in want.items():  # the order the gateway uses between users: with the settled use
        u, acct = key[:2]
        if len(key) == 2 and default.get(u) == acct:
            added[u] = d
    if waiting and why == waiting:  # (the values stay, so does what they add to the order)
        added = state.get("fsterm_added") or {}
    if stage == "observe":  # nothing is in Slurm: the order is Slurm's own
        added = {}
    state["fsterm_added"] = added
    for u, d in added.items():
        if u in facts["fsterm"]:
            facts["fsterm"][u] += d
    tables = state["tables"] if "--table" in opt else []
    if waiting and why == waiting:  # left as they are: nothing written, the table kept
        facts["settled"] = {"t": time.time(), "why": why, "usage_t": usage_t, "site_own": None, "waiting": True, "stage": stage}
        _write(opt["--state"], json.dumps(state), 0o600)
        factsmod.write(opt["--facts"], facts)
        return
    of_partition = {(u.user, u.account, u.partition) for u in users(root) if u.partition} if root is not None else set()
    if stage == "observe":
        return observe(opt, state, facts, want, why, usage_t, of_partition)
    jobs, errors, site_own = write_factors(want, state["jobs"], table=_table_values(tables) if "--table" in opt else None,
                                           of_partition=of_partition)
    plain = {k: v for k, v in want.items() if len(k) == 2}  # (job_submit.lua knows no association for one partition)
    if "--table" in opt:  # what job_submit.lua gives a job at once when it is submitted (by uid: always in the job)
        tables = (tables + [{f"{u} {a}": v for (u, a), v in sorted(plain.items())}])[-2:]
    state.update(jobs=jobs, tables=tables)
    _write(opt["--state"], json.dumps(state), 0o600)  # first: what it wrote is kept whatever follows
    if "--table" in opt:  # (the state already counts this table's values as its own)
        lines = []
        for (u, a), v in sorted(plain.items()):
            try:
                lines.append(f"{pwd.getpwnam(u).pw_uid} {a} {v}\n")
            except KeyError:
                pass
        try:
            _write(opt["--table"], "".join(lines), 0o644)
        except OSError:  # not written: job_submit.lua does not give its values, so they are not this role's
            state["tables"] = tables[:-1]
            _write(opt["--state"], json.dumps(state), 0o600)
            raise
    if facts is not None:  # (with the time they were read: the gateway says when they are old)
        facts["settled"] = {"t": time.time(), "why": why or (errors[0] if errors else None), "usage_t": usage_t, "site_own": site_own,
                            "reset": bool(why), "stage": stage}  # (reset: the values it wrote set back to 0)
        factsmod.write(opt["--facts"], facts)
    if why:
        sys.exit(f"settle: nothing settled, values it wrote set back to 0: {why}")
    if errors:
        sys.exit(f"settle: some SiteFactor could not be written (may this account update jobs: an Operator or Administrator,"
                 f" SlurmUser, root?): {errors[0]}")


def observe(opt, state, facts, want, why, usage_t, of_partition):
    """The observe stage: what a write would do, written to the values file and the standard output, and nothing into
    Slurm. The values file names users and accounts: it is for the site, like the state (the facts give every user the
    reason alone)."""
    plan, site_own = {}, None
    if not why:
        _, _, site_own = write_factors(want, state["jobs"], of_partition=of_partition, plan=plan)
    jobs_of = {}
    for value, ids in plan.items():
        for job in ids:
            jobs_of[job] = value
    values = [{"user": k[0], "account": k[1], "partition": k[2] if len(k) > 2 else "", "site_factor": v}
              for k, v in sorted(want.items())]
    left = sorted(job for job, vs in state["jobs"].items() if [v for v in vs if v])
    out = {"t": time.time(), "stage": "observe", "why": why, "values": values, "jobs_to_change": len(jobs_of),
           "changes": {str(v): len(ids) for v, ids in sorted(plan.items())}, "written_before": len(left)}
    path = opt.get("--values") or os.path.join(os.path.dirname(os.path.abspath(opt["--state"])), "values.json")
    _write(path, json.dumps(out, indent=1), 0o600)
    _write(opt["--state"], json.dumps(state), 0o600)  # (when Slurm's fair-share was last reproduced: no job is in it anew)
    if facts is not None:
        facts["settled"] = {"t": time.time(), "why": why, "usage_t": usage_t, "site_own": site_own, "stage": "observe"}
        factsmod.write(opt["--facts"], facts)
    print(f"settle: observe stage: nothing written into Slurm; the values it would write are in {path}")
    for v in values:
        print(f"  {v['user']} in {v['account']}" + (f" (partition {v['partition']})" if v["partition"] else "") + f": SiteFactor {v['site_factor']}")
    print(f"  waiting jobs it would change: {len(jobs_of)}" + "".join(f"; {n} to {v}" for v, n in out["changes"].items()))
    if left:
        print(f"  {len(left)} job(s) still hold a value an earlier write stage wrote: settle.py reset sets them back to 0")
    if why:
        sys.exit(f"settle: observe stage, and it would not settle: {why}")


def settle_reset(args):
    opt = {k: args[args.index(k) + 1] for k in ("--state", "--table") if k in args}
    lock = _lock(opt["--state"])  # noqa: F841
    state = _load_state(opt["--state"])
    if "--table" in opt:
        _write(opt["--table"], "", 0o644)  # new jobs get nothing from job_submit.lua any more
    known = len(state["jobs"])
    left, errors, _ = write_factors({}, state["jobs"], unlisted_too=True,
                                    table=_table_values(state["tables"]) if state["tables"] else None)
    state["jobs"] = left
    _write(opt["--state"], json.dumps(state), 0o600)
    if errors:
        sys.exit(f"settle: could not set every value back to 0: {errors[0]}")
    print(f"settle: the SiteFactor it wrote set back to 0 (it knew {known} job(s))")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] in ("run", "reset"):
        args, need = sys.argv[2:], ("--usage", "--facts", "--state") if sys.argv[1] == "run" else ("--state",)
        if any(k not in args for k in need) or any(k in args[-1:] for k in ("--usage", "--facts", "--state", "--table", "--stage", "--values")):
            sys.exit(f"settle: {sys.argv[1]} needs {' '.join(k + ' PATH' for k in need)}\n\n{__doc__}")
        try:
            return (settle_run if sys.argv[1] == "run" else settle_reset)(sys.argv[2:])
        except (OSError, subprocess.SubprocessError) as e:  # Slurm cannot be asked, or a file cannot be written
            sys.exit(f"settle: stopped (what it wrote by then is in its state): {e}")
    if sys.argv[1] == "check":  # read-only: the same readings as a run, from Slurm
        try:
            text, exact = readings()
            root = reproducing(text, exact)
            n = sum(1 for u in users(parse_sshare(text)) if u.reported is not None)
        except (OSError, subprocess.SubprocessError) as e:
            sys.exit(f"settle: cannot ask Slurm: {e}")
        except (ValueError, LookupError) as e:  # (LookupError: a column or a layout not read)
            sys.exit(f"settle: cannot read what Slurm printed: {e!r}")
        print(f"user associations: {n}; slurmctld's records: {len(exact)}")
        print("MATCH: this cluster's fair-share values are reproduced outside Slurm" if root is not None else
              "NO MATCH: different algorithm or flags (classic fair-share? DEPTH_OBLIVIOUS?), sshare's layout not parsed, or"
              " Slurm between its priority cycles (try again in a few minutes)")
        sys.exit(0 if root is not None else 1)
    sys.exit(f"settle: no command {sys.argv[1]!r}\n\n{__doc__}")

if __name__ == "__main__":
    main()
