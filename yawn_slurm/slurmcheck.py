# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""Part of `yawn-gateway --check`: read Slurm's own settings (never change them), find the place the shared jobs go
to among those the site has, and say what is missing.

The shared job must never be ahead of anyone, and Slurm, not the gateway, must keep it so where it can:
  - it runs in a place the site already has (a QoS, where Slurm preempts by QoS; a partition, where it preempts by
    partition priority) which every other QoS (partition) that may run on those GPUs can preempt, at once (GraceTime 0,
    no exemption time), by ending or requeueing it (a suspended job keeps its GPU), and which preempts nobody (a
    partition must also share nodes with each model's partition: the shared job goes there, not to its own);
  - the gateway submits it with the largest nice a user may give, so its priority is 1: behind everyone in the queue,
    and preempted also where a job must have the higher priority to preempt;
  - its time is paid by the gateway's account, right below the root of Slurm's tree with Fairshare 0: that account
    then ranks below everyone in fair-share whatever it uses, and no real user's rank moves for it;
  - no group limit that others are held to counts the shared job (the place's, its partition's QoS, the accounts above
    the gateway's): a job the limit holds back waits; it does not preempt.
Others whose jobs may run in that same place are not preempted by it, nor preempt it (Slurm never preempts within one
QoS, or one partition tier): for them the gateway cancels a shared job when one of theirs waits, and a shared job ends
at its time limit at the latest.
The usage recorded per user counts in Slurm only through the settling role of contrib/slurm-settle, at its write stage:
it writes the usage into the SiteFactor of waiting jobs and writes the facts the gateway reads about everyone (without
it, the gateway reads them itself and must see other users' jobs, usage and associations). A user's use is the job of
their default account's association; one for a model's partition alone would make that two jobs.
"""
import json
import os
import pwd
import re
import subprocess
import time

from yawn_slurm import facts as factsmod

GRP = ("GrpTRES", "GrpJobs", "GrpSubmit", "GrpTRESMins", "GrpTRESRunMins", "GrpWall")  # limits shared by a group


def _run(args, env=None):
    r = subprocess.run(args, capture_output=True, text=True, timeout=60, env=env)
    if r.returncode != 0:
        raise OSError(r.stderr.strip() or f"exit {r.returncode}")
    return r.stdout


def seconds(t):
    """'00:00:00', '1-00:00:00', '30 sec', '0', '' -> seconds."""
    t = (t or "").strip().split()[0] if (t or "").strip() else ""
    if not t or t.upper() in ("UNLIMITED", "INFINITE", "NONE"):
        return 0
    days, _, rest = t.rpartition("-")
    parts = [int(p) for p in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return (int(days) if days else 0) * 86400 + parts[-3] * 3600 + parts[-2] * 60 + parts[-1]


def script_value(path, pattern):
    try:
        text = open(path).read()
    except OSError:
        return None
    m = re.search(pattern, text, re.M)
    return m.group(1) if m else None


NICE = 2147483645  # the largest nice a user may give a job (NICE_OFFSET - 3: slurm_opt.c); its priority is then 1
KINDS = {"preempt/qos": "QoS", "preempt/partition_prio": "partition"}  # what a place is, as Slurm preempts


def words(mode):
    return set((mode or "").lower().replace(" ", "").split(","))


def check_slurm(models, say, note, me=None, poll_s=5, facts=None, standby=None, lowest=None, place=None, chosen=None, do=None,
                time_min=60):
    """Says what Slurm's settings mean for the gateway. `standby` (a list): the checks the shared jobs' place rests on
    (never ahead of anyone, taken back at once) that fail are added to it, for the gateway to read while it runs.
    `lowest`: {partition: the users' lowest QoS there}, for the order of shared requests in a server. `place`: the place
    the config names, or None (then the one that fits, if one alone does). `chosen` (a dict): set to {"kind": "QoS" or
    "partition", "name": ...} when a place is found. `do(text)`: a command an administrator would run (else a note).
    `time_min`: the shared jobs' time limit.
    -> False if Slurm's settings could not be read (then nothing is known), else True."""
    me = me or pwd.getpwuid(os.getuid()).pw_name
    do = do or (lambda text: note("to do: " + text))

    def need(ok, text, why):  # the explanation only when it is wrong
        say(ok, text if ok else f"{text}: {why}")

    def hold(ok, text, why):  # a check the shared jobs' place rests on
        need(ok, text, why)
        if not ok and standby is not None:
            standby.append(f"{text}, but {why.split(';')[0]}")

    try:
        conf = {}
        for line in _run(["scontrol", "show", "config"]).splitlines():
            k, sep, v = line.partition("=")
            if sep:
                conf[k.strip()] = v.strip()
        qos = {}
        for line in _run(["sacctmgr", "-n", "-P", "show", "qos",
                          "format=Name,GraceTime,Preempt,PreemptMode,UsageFactor,PreemptExemptTime," + ",".join(GRP) + ",Flags"]).splitlines():
            f = line.split("|")
            if len(f) >= 12 and f[0]:
                qos[f[0]] = dict(grace=seconds(f[1]), preempt=set(filter(None, f[2].split(","))), mode=f[3].lower(),
                                 exempt=seconds(f[5]) if f[5].strip() else None, grp=[f"{k}={v}" for k, v in zip(GRP, f[6:12]) if v],
                                 flags=set(filter(None, (f[12] if len(f) > 12 else "").lower().split(","))))
        cluster = conf.get("ClusterName")
        assoc, accounts, alone, shares = [], {}, [], {}
        for line in _run(["sacctmgr", "-n", "-P", "show", "assoc"] + (["where", f"cluster={cluster}"] if cluster else [])
                         + ["format=Account,User,QOS,ParentName," + ",".join(GRP) + ",Partition,Fairshare"]).splitlines():
            f = line.split("|")
            if len(f) >= 11:
                assoc.append((f[0], f[1], set(filter(None, f[2].split(",")))))
                if f[10]:
                    alone.append((f[0], f[1], f[10]))
                if not f[1]:  # an account's own row: the account above it, its limits, its Fairshare
                    accounts[f[0]] = (f[3], [f"{k}={v}" for k, v in zip(GRP, f[4:10]) if v])
                    shares[f[0]] = f[11].strip() if len(f) > 11 else ""
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        say(False, f"cannot read Slurm's settings (scontrol show config, sacctmgr show qos/assoc): {e}")
        return False
    try:  # every partition: all that share the nodes count
        allp = {}
        for line in _run(["scontrol", "-a", "show", "partition", "-o"]).splitlines():  # -a: also those hidden from this
            # account (Hidden, or AllowGroups without it: partition_mgr.c), whose jobs share the nodes all the same
            info = dict(re.findall(r"(\S+?)=(.*?)(?= \S+=|$)", line))  # (a value may hold a blank: a group's name)
            if info.get("PartitionName"):
                allp[info["PartitionName"]] = info
        hosts = {n: set(_run(["scontrol", "show", "hostnames", i["Nodes"]]).split()) if i.get("Nodes") not in (None, "", "(null)") else set()
                 for n, i in allp.items()}
    except (OSError, subprocess.SubprocessError) as e:
        say(False, f"cannot read the partitions ({e})")
        return False

    need(conf.get("PriorityType") == "priority/multifactor" and "NO_FAIR_TREE" not in conf.get("PriorityFlags", "").upper(),
         "priorities by Fair Tree (contrib/slurm-settle reproduces Fair Tree)",
         f"PriorityType={conf.get('PriorityType')}, PriorityFlags={conf.get('PriorityFlags') or '(none)'}")
    need("INCR_ONLY" not in conf.get("PriorityFlags", "").upper(), "no PriorityFlags=INCR_ONLY",
         "with it Slurm never lowers a waiting job's priority when its user's own use lowers their fair-share, while the"
         " SiteFactor the settling role writes lowers it at once: the same use would count differently (priority_multifactor.c)")
    hl = conf.get("PriorityDecayHalfLife")
    need(hl is None or seconds(hl) > 0, "usage decays (PriorityDecayHalfLife above 0)",
         "it is 0: usage then does not decay (Slurm clears it only every PriorityUsageResetPeriod, if one is set); the"
         " settling role does not handle that")
    reset = conf.get("PriorityUsageResetPeriod", "NONE").upper()
    need(reset == "NONE", "usage is not cleared on a schedule (PriorityUsageResetPeriod=NONE)",
         f"it is {reset}: Slurm clears usage then, and the gateway's recorded use would not be cleared with it")
    exempt_prio = re.search(r"min_exempt_priority=(\d+)", conf.get("PreemptParameters", "").lower())
    hold(not exempt_prio or int(exempt_prio.group(1)) > 0, "the shared job's priority (1) is not above"
         " PreemptParameters=min_exempt_priority", "it is 0, so no job can preempt the shared job (interfaces/preempt.c)")
    mine = set().union(*[q for _, u, q in assoc if u == me]) if any(u == me for _, u, _ in assoc) else set()
    seen = []

    def jobs():  # (user, account, QoS, state) of the jobs Slurm shows this account, read once
        if not seen:
            seen.append(factsmod.records(["squeue", "-a", "-h"], "%u|%a|%q|%T", 60, lambda a, t, env=None: _run(a, env)))
        return seen[0]
    of = "" if "jobs" not in conf.get("PrivateData", "").lower() else " (of the jobs this account may see: PrivateData hides others')"
    ptype, gmode = conf.get("PreemptType", ""), conf.get("PreemptMode", "OFF").lower()
    kind = KINDS.get(ptype)

    def preempt_also():  # what turning preemption by QoS on changes for others, counted before it is changed
        live = sorted({(a, b) for a, v in qos.items() for b in v["preempt"] if b in qos})
        now = "; the preemption by partition priority this cluster uses now stops" if "partition_prio" in ptype else ""
        if not live:
            return "no other QoS names one to preempt, so nothing else changes" + now
        try:
            running = [q_ for _, _, q_, st in jobs() if st == "RUNNING"]
        except (OSError, subprocess.SubprocessError) as e:
            return f"QoS start to preempt others' jobs as their Preempt lists say (how many run now cannot be read: {e}){now}"
        return "QoS start to preempt others' jobs as their Preempt lists say: " + ", ".join(
            f"{b} by {', '.join(a for a, b2 in live if b2 == b)} ({running.count(b)} running now{of})" for b in sorted({b for _, b in live})) + now

    cluster_exempt = seconds(conf.get("PreemptExemptTime", "NONE"))  # (NONE when not set)

    def exempt_in(y, pq):  # as Slurm takes it: the first set of the partition's QoS and the job's (the job's first if it
        order = [y, pq] if y in qos and "overpartqos" in qos[y]["flags"] else [pq, y]  # has OverPartQOS), else the cluster's
        return next((qos[o]["exempt"] for o in order if o in qos and qos[o]["exempt"] is not None), cluster_exempt)  # (acct_policy.c)

    def allowed_in(n):  # scontrol shows DenyQos instead of AllowQos when the partition denies some (names regardless of case)
        if allp[n].get("DenyQos"):
            return {o for o in qos if o.lower() not in allp[n]["DenyQos"].lower().split(",")}
        allow = allp[n].get("AllowQos", "ALL")
        return set(qos) if allow.upper() == "ALL" else {o for o in qos if o.lower() in allow.lower().split(",")}

    def tier(n):
        try:
            return int(allp[n].get("PriorityTier", "1"))
        except ValueError:
            return 1
    visible = any(a == "root" and not u for a, u, _ in assoc)  # with PrivateData=users slurmdbd shows a user only what is
    # below their own associations and the accounts they coordinate (as_mysql_assoc.c): root's row, above all, means everything
    try:  # the account the shared jobs run under (no --account: the default one)
        acct = factsmod.default_accounts(_run(["scontrol", "show", "assoc_mgr", "flags=users", f"users={me}"])).get(me, "")
        need(bool(acct), f"slurmctld knows {me}'s default account", "it has no record of them (no association yet, or not yet"
             " sent by slurmdbd)")
        acct = acct or None
    except (OSError, LookupError, subprocess.SubprocessError) as e:
        say(False, f"cannot read {me}'s default account ({e})")
        acct = None
    parts, default_p = {}, next((n for n, i in allp.items() if i.get("Default") == "YES"), None)
    for name, m in models.items():
        p = m.partition or default_p  # (a job script that names none goes to the default partition)
        if p:
            parts.setdefault(p, []).append(name)
        else:
            note(f"model {name}: no #SBATCH --partition in its job script, and no default partition; every partition is checked")
    for p in [p for p in parts if p not in allp]:
        say(False, f"partition {p}: no such partition")
    parts = {p: v for p, v in parts.items() if p in allp} or ({n: [] for n in allp} if not parts else {})

    # ---- the gateway's account: it pays for the shared jobs' time, and must rank below everyone for it ----
    if acct is not None:
        known = acct.lower() in {a.lower() for a in accounts}
        if known:
            up, share = accounts[next(a for a in accounts if a.lower() == acct.lower())][0], shares.get(acct, "")
            ok = up.lower() == "root" and share == "0"
            hold(ok, f"the account {acct} that pays for the shared jobs' time is right below root, with Fairshare 0",
                 f"it is below {up or '(none)'}, with Fairshare {share or '(not shown)'}; the shared jobs' time is paid by it,"
                 " so it must rank below every real user whatever it uses, and its use must move nobody else's rank (Fair Tree"
                 " compares an account with its siblings by shares over use)")
            if not ok:
                do(f"sacctmgr -i modify account where name={acct} set parent=root fairshare=0")
        elif visible:
            hold(False, f"the account {acct} that pays for the shared jobs' time is right below root, with Fairshare 0",
                 "sacctmgr shows no such account")
        else:
            note(f"the account {acct} that pays for the shared jobs' time is not shown here (PrivateData=users in"
                 f" slurmdbd.conf?): it must be right below root, with Fairshare 0; an administrator can look: sacctmgr show assoc"
                 f" where account={acct} format=Account,User,ParentName,Fairshare")
        if visible:
            with_me = sorted({u for a, u, _ in assoc if u and u != me and a.lower() == acct.lower()})
            hold(not with_me, f"the account {acct} holds no user but {me}", f"it also holds {', '.join(with_me)}, whose"
                 " jobs would rank below everyone's with it")

    def above(a):  # the account and the accounts above it
        out = []
        while a and a not in out:
            out.append(a)
            a = accounts.get(a, ("", []))[0]
        return out
    if not visible:
        say(False, f"other users' associations can be read here, to check that no group limit of the accounts {me} is in is"
                   " shared with others, and that no association is for a model's partition alone (PrivateData=users in"
                   " slurmdbd.conf? It shows a user only their own associations, and those of the accounts they coordinate)")
        note(f"these were not checked; an administrator can look: sacctmgr show assoc format=Account,User,QOS,Partition,"
             f"GrpTRES,GrpJobs,GrpSubmit (no Grp limit above {me} that others count toward; no Partition set for a model's"
             " partition)")
    else:
        shared = []
        for a in sorted({x for a_, u, _ in assoc if u == me for x in above(a_)}):
            with_others = {u for a_, u, _ in assoc if u and u != me and a in above(a_)}
            if accounts.get(a, ("", []))[1] and with_others:
                shared.append(f"account {a} has {', '.join(accounts[a][1])}, which {len(with_others)} other user(s) are held to")
        hold(not shared, f"no group limit of the accounts {me} is in is shared with others",
             "; ".join(shared) + ": the shared job counts toward it, so they would wait for it")
        named = sorted({f"{a}/{u}" if u else a for a, u, pp in alone if pp in parts})
        need(not named, "no association is for a model's partition alone",
             f"these are: {', '.join(named)}; a user's use is the job of their default account's association, and with one"
             " for the partition alone it would be another job")

    def users_of(x):  # who else may run jobs in the place (None: not known here)
        if kind == "QoS":
            if not visible:
                return None
            return sorted({u or f"account {a}" for a, u, qs in assoc if x in qs and u != me
                           and (u or any(u2 and u2 != me for a2, u2, _ in assoc if a2 == a))})
        lists = factsmod.account_lists(allp[x], {a.lower() for a, _, _ in assoc} if visible else None)
        if lists[0] is None and not lists[1]:
            return ["every account"]
        if not visible:
            return None
        up = factsmod.parents(accounts)
        return sorted({u for a, u, _ in assoc if u and u != me and factsmod.admitted(*lists, factsmod.lineage(a, up))})

    def modes(mode_text):  # how a job there is preempted (GANG, PRIORITY and WITHIN are left out: preempt_*.c)
        w = words(mode_text) - {"gang", "priority", "within", ""}
        if not w & {"requeue", "cancel"} or w & {"suspend", "off"}:
            return f"it is preempted by {mode_text.upper() or 'OFF'}; it must be ended or requeued (REQUEUE or CANCEL: a suspended job keeps its GPU)"
        return None

    def qos_fails(x):  # why QoS x cannot be the place, for the models' partitions
        q, out = qos[x], []
        if q["preempt"] - {x}:
            out.append(f"QoS {x} preempts {', '.join(sorted(q['preempt'] - {x}))}: a waiting shared job could stop their jobs")
        why = modes(gmode if q["mode"] in ("", "cluster") else q["mode"])
        if why:
            out.append(f"QoS {x}: {why}")
        if q["grace"]:
            out.append(f"QoS {x} has GraceTime {q['grace']} s: a preempted shared job would run that long more, while the job"
                       " that wants the GPU waits")
        if q["grp"] and users_of(x) != []:
            out.append(f"QoS {x} has {', '.join(q['grp'])}, which " + ("others may be held to as well (they cannot be seen"
                       " here)" if users_of(x) is None else "the others who may use it are held to as well") + ": they would wait for the shared job")
        for p in sorted(parts):
            if x not in allowed_in(p):
                out.append(f"partition {p} does not allow QoS {x} (AllowQos, DenyQos)")
                continue
            ex = exempt_in(x, allp[p].get("QoS"))
            if ex:
                out.append(f"QoS {x} in partition {p} has a PreemptExemptTime of {ex} s, and meanwhile the shared job cannot be preempted")
            pq = allp[p].get("QoS", "N/A")
            if pq in qos and qos[pq]["grp"]:
                out.append(f"partition {p}'s QoS {pq} has {', '.join(qos[pq]['grp'])}: the shared job counts toward them, so"
                           " the others would wait for it")
            near = sorted(n for n in allp if n == p or hosts[n] & hosts[p])
            on = set().union(*[allowed_in(n) for n in near]) - {x}
            missing = sorted(o for o in on if x not in qos[o]["preempt"])
            if not on:
                out.append(f"no other QoS may run on the nodes of partition {p}: Slurm would take a shared job's GPU back for nobody")
            if missing:
                out.append(f"on the nodes of partition {p} ({', '.join(near)}), these QoS cannot preempt {x}: {', '.join(missing)}")
        return out

    def part_fails(x):  # why partition x cannot be the place
        out, info = [], allp[x]
        if not hosts[x]:
            return [f"partition {x} has no nodes"]
        for p in sorted(p for p, names in parts.items() if names and not hosts[p] & hosts[x]):  # (a shared job goes to the
            # place, not to its job script's partition: Slurm starts it only on a node of the place that has what it asks for)
            out.append(f"partition {x} has none of the nodes of partition {p}, where the job scripts of {', '.join(parts[p])}"
                       " run: Slurm would not start their shared jobs there")
        low = sorted(n for n in allp if n != x and hosts[n] & hosts[x] and tier(n) <= tier(x))
        if not any(hosts[n] & hosts[x] for n in allp if n != x):
            out.append(f"no other partition shares the nodes of partition {x}: Slurm would take a shared job's GPU back for nobody")
        if low:
            out.append(f"partition(s) {', '.join(low)} share its nodes at a PriorityTier not above its {tier(x)}: their jobs cannot"
                       " preempt the shared job" + (", and it could preempt theirs" if any(tier(n) < tier(x) for n in low) else ""))
        why = modes(info.get("PreemptMode", gmode))
        if why:
            out.append(f"partition {x}: {why}")
        grace = seconds(info.get("GraceTime", "0"))
        if grace:
            out.append(f"partition {x} has GraceTime {grace} s: a preempted shared job would run that long more, while the job"
                       " that wants the GPU waits")
        ex = max([exempt_in(y, info.get("QoS")) for y in mine] or [exempt_in(None, info.get("QoS"))])
        if ex:
            out.append(f"partition {x}: a PreemptExemptTime of {ex} s, and meanwhile the shared job cannot be preempted")
        pq = info.get("QoS", "N/A")
        if pq in qos and qos[pq]["grp"] and users_of(x) != []:
            out.append(f"partition {x}'s QoS {pq} has {', '.join(qos[pq]['grp'])}, which the others in it are held to as well:"
                       " they would wait for the shared job")
        return out

    def admits(x):  # why partition x does not let the gateway's jobs in, or None
        info = allp[x]
        if acct is not None:
            lists = factsmod.account_lists(info, {a.lower() for a, _, _ in assoc} if visible else None)
            if not factsmod.admitted(*lists, factsmod.lineage(acct, factsmod.parents(accounts))):
                return f"partition {x} does not let in the account {acct} (AllowAccounts, DenyAccounts)"
        groups = info.get("AllowGroups", "ALL")
        try:
            names = set(groups.split(","))
            if groups.upper() != "ALL" and not factsmod.in_groups(me, names, factsmod.group_members(names)):
                return f"partition {x} does not let in {me} (AllowGroups)"
        except (OSError, KeyError) as e:
            return f"partition {x}: cannot read {me}'s groups ({e})"
        return None

    def usable(x):  # why the gateway's account may not use the place, or None
        if kind == "QoS":
            return None if x in mine else f"the account {me} may not use QoS {x}"
        if mine and not mine & allowed_in(x):
            return f"partition {x} allows none of the QoS {me} may use (AllowQos, DenyQos)"
        return admits(x)

    def first_command(x):  # what lets the gateway's account use a place that fits
        if kind == "QoS":
            return f"sacctmgr -i modify user where name={me} set qos+={x}"
        return (f"in slurm.conf, add {acct or 'the account of ' + me} to the AllowAccounts of partition {x} (or {me}'s group to its"
                " AllowGroups), then: scontrol reconfigure")

    if kind == "QoS":  # the shared jobs run in the models' partitions
        for p in sorted(parts):
            if acct is not None:
                known = {a.lower() for a, _, _ in assoc} if visible else None  # (slurmdbd shows others' only to the privileged)
                lists, chain = factsmod.account_lists(allp[p], known), factsmod.lineage(acct, factsmod.parents(accounts))
                ok, line = factsmod.admitted(*lists, chain), f"partition {p}: jobs of the account {acct} may run there"
                if visible or ok == factsmod.admitted(*lists, chain.union(*(x for x in lists if x))):
                    say(ok, line + " (AllowAccounts, DenyAccounts)")
                else:  # (Slurm looks at the accounts above it too, and one the partition names could be among them)
                    note(f"{line}: not known here (the accounts above {acct} are not shown, and AllowAccounts or DenyAccounts"
                         " may name one)")
            groups = allp[p].get("AllowGroups", "ALL")
            try:  # (the rest is checked all the same)
                names = set(groups.split(","))
                say(groups.upper() == "ALL" or factsmod.in_groups(me, names, factsmod.group_members(names)),
                    f"partition {p}: {me} is in its AllowGroups")
            except (OSError, KeyError) as e:
                say(False, f"partition {p}: cannot read {me}'s groups ({e})")
    name = None
    if kind is None:  # preemption that no place of the site can stand for
        hold(False, "Slurm preempts jobs (by QoS or by partition priority), so that any job takes a shared job's GPU back at once",
             f"PreemptType={ptype or '(not set)'}: with no preemption, nothing the site has puts a shared job behind everyone;"
             " the gateway starts no shared job (users' own jobs from llm-up still serve them)")
        nodes = ",".join(sorted(set().union(*[hosts[p] for p in parts]) if parts else set()))
        note("this cluster has no place for a shared job that leaves the rest of it as it is; each way to make one changes"
             " how Slurm preempts for everyone. The choices:")
        note("(1) leave it so: users serve a model from their own jobs (llm-up --time); no model is shared")
        note(f"(2) preemption by partition priority: PreemptType=preempt/partition_prio and PreemptMode=CANCEL, and a partition"
             f" for the shared jobs below the others on their GPUs (PartitionName=yawn Nodes={nodes or '<the GPU nodes>'}"
             f" PriorityTier=0 PreemptMode=CANCEL AllowAccounts={acct or '<the account of ' + me + '>'}), the other partitions"
             " at PriorityTier 1 or above. For everyone: a partition of a higher tier then preempts the jobs of one of a lower"
             " tier on the same nodes (give PreemptMode=OFF to those that must not be preempted)")
        note(f"(3) preemption by QoS: PreemptType=preempt/qos and PreemptMode=CANCEL, a QoS for the shared jobs that every other"
             f" QoS lists in its Preempt (sacctmgr -i add qos yawn; sacctmgr -i modify qos where name=<each other QoS> set"
             f" preempt+=yawn; sacctmgr -i modify user where name={me} set qos+=yawn). For everyone: {preempt_also()}")
    else:
        cands = sorted(qos) if kind == "QoS" else sorted(allp)
        fails = {x: (qos_fails if kind == "QoS" else part_fails)(x) for x in cands}
        if place is not None:
            exists = place in cands
            hold(exists, f"the place the config names for the shared jobs ({kind} {place}) exists", f"Slurm knows no {kind} {place}"
                 + (" (Slurm preempts by QoS here, so the place is a QoS)" if kind == "QoS" and place in allp else
                    " (Slurm preempts by partition priority here, so the place is a partition)" if kind == "partition" and place in qos else ""))
            if exists:
                why = usable(place)
                hold(not why, f"the account {me} may use {kind} {place}", why or "")
                if why:
                    do(first_command(place))
                for f in fails[place]:
                    hold(False, f"{kind} {place} keeps the shared jobs behind everyone", f)
                name = place if not why and not fails[place] else None
        else:
            fit = [x for x in cands if not fails[x]]
            mine_fit = [x for x in fit if not usable(x)]
            if len(mine_fit) == 1:
                name = mine_fit[0]
            elif mine_fit:
                hold(False, "one place for the shared jobs", f"several {kind} that {me} may use keep the shared jobs behind"
                     f" everyone: {', '.join(mine_fit)}; name the one to use in the config (\"place\")")
            else:
                tried = [x for x in cands if not usable(x)]
                hold(False, f"a {kind} for the shared jobs that every other one on their GPUs can preempt", (
                    "; ".join(f"{x}: {fails[x][0]}" for x in tried) if tried else f"{me} may use none") + (
                    f"; of the others, these would keep them behind everyone: {', '.join(fit)}" if fit else
                    "; and no other does"))
                for x in fit:
                    do(first_command(x) + "   (any one of these)" if len(fit) > 1 else first_command(x))
                if not fit and kind == "QoS":
                    near = sorted({n for p in parts for n in allp if n == p or hosts[n] & hosts[p]})
                    others = sorted(set().union(*[allowed_in(n) for n in near]) if near else set(qos))
                    new = next(n for n in ("yawn", "yawn-shared", "yawn-shared2", "yawn-shared3") if n not in qos)
                    note("no QoS of this cluster can be the place; the lightest way to make one (it changes no other job's"
                         " preemption: only that the QoS listed may preempt the new one; a QoS added later needs the same):")
                    do(f"sacctmgr -i add qos {new}")
                    do(f"sacctmgr -i modify qos where name={','.join(others) or '<each QoS on those GPUs>'} set preempt+={new}")
                    do(f"sacctmgr -i modify user where name={me} set qos+={new}")
                    for p in sorted(n for n in near if not allp[n].get("DenyQos") and allp[n].get("AllowQos", "ALL").upper() != "ALL"):
                        do(f"in slurm.conf, let partition {p} allow QoS {new} (AllowQos), then: scontrol reconfigure")
                elif not fit:
                    nodes = sorted(set().union(*[hosts[p] for p in parts]) if parts else set())
                    floor = min([tier(n) for n in allp if hosts[n] & set(nodes)] or [1])
                    if floor > 0:
                        note("no partition of this cluster can be the place; the lightest way to make one (it changes no other"
                             " partition):")
                        do(f"in slurm.conf: PartitionName=yawn Nodes={','.join(nodes) or '<the GPU nodes>'} PriorityTier={floor - 1}"
                           f" PreemptMode=CANCEL AllowAccounts={acct or '<the account of ' + me + '>'}; then: scontrol reconfigure")
                    else:
                        note("no partition of this cluster can be the place, and none can be put below those on these GPUs"
                             " (their lowest PriorityTier is 0) without raising the others, which changes the order for everyone")
        if name is not None:
            say(True, f"the shared jobs go to {kind} {name}" + ("" if place else " (the one that fits)") +
                f", with --nice={NICE} (priority 1) and a time limit of {time_min:g} min")
            if chosen is not None:
                chosen.update(kind=kind, name=name)
            others = users_of(name)
            if others is None:
                note(f"whether others may run jobs in {kind} {name} too is not shown here (PrivateData=users)")
            elif others:
                within = kind == "QoS" and "within" in words(qos[name]["mode"]) | words(gmode)
                note(f"{kind} {name} is open to others too ({', '.join(others[:8])}{', ...' if len(others) > 8 else ''}): their"
                     f" jobs and the shared ones do not preempt each other" + (" (but for WITHIN, by which theirs preempt the"
                     " shared ones, of priority 1)" if within else "") + f", so the gateway cancels a shared job when one of"
                     f" theirs waits for its GPU (seen every poll_s, {poll_s:g} s), and a shared job ends after {time_min:g} min at"
                     " the latest" + (" (PrivateData=jobs hides their jobs from the gateway: only the time limit bounds their wait)"
                                      if "jobs" in words(conf.get("PrivateData")) else ""))
    if standby is not None:  # (the gateway, while it runs: the checks above are those the shared jobs' place rests on)
        return True
    if not facts:  # it reads the facts about everyone itself
        hidden = {"jobs", "usage", "users", "accounts"} & set(conf.get("PrivateData", "").lower().replace(" ", "").split(","))
        need(not hidden, "the gateway can see other users' jobs, usage and associations (it reads them itself: no \"facts\" set)",
             f"PrivateData={conf.get('PrivateData')}; leave it as it is and set up the settling role instead (contrib/slurm-settle),"
             " which may see them, and point \"facts\" at the file it writes")

    for part, qs in sorted((lowest or {}).items()):  # a QoS that preempts by priority is ordered by priority alone
        by_prio = sorted(q for q in qs if q in qos and qos[q]["preempt"] & set(qs)
                         and {"priority", "unknown"} & set(qos[q]["mode"].replace(" ", "").split(",")))
        if by_prio:
            note(f"partition {part or '(the default)'}: the users' lowest QoS {', '.join(by_prio)} preempt others of them only"
                 " when their job has the higher priority (PRIORITY in its PreemptMode, or a mode sacctmgr prints as unknown),"
                 " so Slurm orders those jobs by priority, while a shared server's order puts them by the chain of \"can"
                 " preempt\": parts of requests that wait in the server may start in another order than Slurm's")
    kill = seconds(conf.get("KillWait", "30"))
    age = seconds(conf.get("MinJobAge", "300"))
    need(age == 0 or age > kill + poll_s, f"Slurm keeps an ended job long enough for the gateway to see how it ended (MinJobAge"
         f" above KillWait + poll_s = {kill + poll_s:g} s)",
         f"MinJobAge is {age} s; Slurm counts it from when it stops a job, which may complete for up to KillWait first. A job"
         " Slurm stopped could be taken for a broken model: raise MinJobAge or lower poll_s")
    for name, m in models.items():
        st = script_value(m.sbatch, r"--shutdown-timeout[= ](\d+)")
        need(st is not None and int(st) < kill, f"model {name}: requests already running get time to finish when Slurm stops the job"
             f" (--shutdown-timeout below KillWait={kill} s)",
             "its job script has no --shutdown-timeout, so they would be cut at once" if st is None else
             f"it is {st} s, and Slurm kills the job after KillWait")
    complete = seconds(conf.get("CompleteWait", "0"))
    if complete:
        note(f"CompleteWait={complete:g}: while a job completes, Slurm starts no job anywhere for up to that long (job_scheduler.c,"
             f" backfill.c); a shared job completes each time it is preempted (up to KillWait={kill:g} s and the node's Epilog),"
             " so each preemption may hold everyone's jobs back that long, as the end of any job does")
    site = conf.get("PrioritySiteFactorPlugin", "")
    need(site in ("", "(null)"), "no site_factor plugin (PrioritySiteFactorPlugin unset)",
         f"it is {site}; it would overwrite the SiteFactor the settling role writes (contrib/slurm-settle)")
    if "job_env" in conf.get("AccountingStoreFlags", "").lower().replace(" ", "").split(","):
        note("Slurm records each batch job's environment (AccountingStoreFlags has job_env): sacct --env-vars shows it to the"
             " job's owner, to the coordinators of its account or of an account above it, and to Operators and Administrators."
             " A job's environment holds the token its worker registers with, and whoever reads it can register in that job's"
             " place while it runs and get what is sent to it: for a shared job, every user's requests for that model; for a"
             " user's own job, that user's (an own job's token serves only the job it first registered for, and one whose job"
             " never registered could be used for a later job of that user by whoever may set that job's comment:"
             " SECURITY.md)")
    closed = ("so use of the shared models would count in nobody's priority: the gateway sends them no request (users' own"
              " jobs from llm-up still serve them)")
    if not facts:
        say(False, "the shared models are open: a settling role at its write stage makes their use count in Slurm's"
                   f" priority (\"facts\" is set): no settling role is set up, {closed}; see contrib/slurm-settle")
        return True
    params = {p.split("=", 1)[0].strip(): p.split("=", 1)[1].strip() if "=" in p else ""
              for p in conf.get("SlurmctldParameters", "").lower().split(",")}
    if "rl_enable" in params:
        note(f"slurmctld limits RPC rates (rl_enable: {params.get('rl_bucket_size') or 30} requests at once, then"
             f" {params.get('rl_refill_rate') or 2} every {params.get('rl_refill_period') or 1} s, per user; beyond it a command"
             " waits a second and tries again): a run of the settling role sends about a dozen requests to read, and one for"
             " each waiting job whose SiteFactor changes (scontrol sends one for each job of its list), so with many such jobs"
             " a run takes longer. Raise rl_bucket_size or rl_refill_rate, or run it less often (no less often than"
             " PriorityCalcPeriod); SlurmUser and root are not limited")
    try:  # (when they were read from Slurm: a run Slurm did not fully answer rewrites only the users' own jobs)
        with open(facts) as f:
            d = json.load(f)
        age, settled = time.time() - float(d["t"]), d.get("settled") or {}
    except (OSError, ValueError, AttributeError, KeyError, TypeError) as e:
        say(False, f"the facts the settling role writes ({facts}) can be read here: {getattr(e, 'strerror', None) or e}; run it"
                   " once now, then on a schedule (contrib/slurm-settle)")
        return True
    need(age < max(600, 60 * poll_s), f"the settling role read the facts from Slurm lately ({facts})",
         f"it last read them {age / 60:.0f} min ago; is its schedule running, and does Slurm answer it?")
    stage = settled.get("stage")
    if not settled.get("t"):
        say(False, f"the shared models are open: the settling role has not run yet, {closed}")
    elif stage != "write":
        say(False, "the shared models are open: the settling role writes the values (its write stage): it is at its stage"
                   f" {stage or 'observe'}, where it shows the values it would write and writes none, {closed}")
    else:
        say(True, "the settling role writes the values (its write stage): the shared models are open")
    if settled.get("waiting"):  # Slurm between its priority cycles: the values stay as they are meanwhile
        note(f"the settling role waits: {settled.get('why')}")
    else:
        need(not settled.get("why"), "the settling role settled at its last run", f"it did not: {settled.get('why')}" + (
             "; the values it wrote are set back to 0, and the gateway sends no request to the shared models until it settles"
             " again" if settled.get("reset") else ""))
    if isinstance(settled.get("usage_t"), (int, float)) and isinstance(settled.get("t"), (int, float)):
        late = settled["t"] - settled["usage_t"]
        need(late < max(900, 60 * poll_s), "the gateway wrote its usage file lately (as the settling role read it)",
             f"{late / 60:.0f} min before the settling role read it; is the gateway running, in the directory the settling"
             " role reads?")
    if settled.get("site_own"):
        note(f"{settled['site_own']} waiting job(s) have a SiteFactor of the site's own (a job_submit plugin, an administrator):"
             " the settling role leaves them alone, so the shared model's use does not count for them")
    return True
