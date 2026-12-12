#!/bin/bash
# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: GPL-2.0-or-later
# Ground-truth check inside a real Slurm, run as root. The settling role (settle.py run, as a user with
# AdminLevel=Operator) writes the SiteFactor of waiting probe jobs for WHO's service use; then WHO really uses the
# same, and the probes' priorities are compared. Nothing is added to Slurm.
# Set: X = a scratch directory, OP = the Operator user, SVC = the service account's user (the gateway's: the use
# file is theirs, and their own jobs bound the use it may book), NODE = a node for a probe partition (made DOWN:
# probes wait there eligible, so Slurm gives them a priority and sprio lists them), USERS = users with one probe each,
# WHO = the user whose use is settled and then made real: CPUS x SECS x BILL (the billing of one CPU) must change
# their rank, for Fair Tree ranks.
: "${X:?} ${OP:?} ${SVC:?} ${NODE:?} ${USERS:?} ${WHO:?}"; CPUS=${CPUS:-4}; SECS=${SECS:-300}; BILL=${BILL:-2}
G="$(cd "$(dirname "$0")/../../.." && pwd)"; C="$G/contrib/slurm-settle/settle.py"; USE=$((CPUS * BILL * SECS))
log() { echo "[$(date +%T)] $*"; }
ended() { while squeue -h -j "$1" -t PD,CF,R,CG -o %i 2>/dev/null | grep -q .; do sleep 3; done; sleep 75; }   # that job ended, its usage counted
prio() { for j in $(squeue -h -t PD -n probe -o %i | sort -n); do echo "$(squeue -h -j $j -o '%u %Q') $(sprio -h -j $j -o %S | tr -d ' ')"; done | sort; }
as() { u=$1; shift; su -p -s /bin/bash "$u" -c "PATH='$PATH'; $*"; }   # the same Slurm as root's (su resets PATH, -p keeps the rest)
settle() { as "$OP" "python3 '$C' $* ; echo \"    exit \$?\""; }
scontrol show partition probe >/dev/null 2>&1 || scontrol create PartitionName=probe Nodes="$NODE" State=DOWN
mkdir -p $X/svc $X/op; chmod 755 $X $X/svc $X/op; chown "$SVC" $X/svc; chown "$OP" $X/op   # the use file is SVC's; OP writes
RUN="run --stage write --usage $X/svc/usage.json --facts $X/op/facts.json --state $X/op/state.json"
log "the service's own job, through which the use came ($CPUS CPUs for $SECS s)"
S=$(sbatch --parsable --uid="$SVC" -c $CPUS -J service -o /dev/null -D /tmp --wrap "sleep $SECS")
for u in $USERS; do sbatch --uid=$u -p probe -J probe -o /dev/null -D /tmp --wrap true > /dev/null; done
H=$(sbatch --parsable --uid=$WHO -p probe -J hidden --begin=now+1day -o /dev/null -D /tmp --wrap true)
scontrol update JobId=$H SiteFactor=77   # the site's own value, on a job sprio does not list (it waits for a begin time)
ended $S
sshare -a -l -P > $X/s0.txt
log "before: fair-share (account|user|usage|fairshare)"; cut -d'|' -f1,2,5,8 $X/s0.txt | sed 's/^/    /'
python3 "$C" check | sed 's/^/    /'
log "before: probe jobs (user priority site)"; prio | tee $X/p0.txt | sed 's/^/    /'
as "$SVC" "umask 022; echo '{\"t\": '\$(date +%s)', \"usage\": {\"$WHO\": $USE}}' > $X/svc/usage.json"   # as the gateway writes it (it makes it group-readable; here anyone may read it)
log "settle.py run as $OP, $WHO used $USE:"; settle $RUN
sleep 5
log "A: usage unchanged, SiteFactor written by the settling role (user priority site)"; prio | tee $X/pA.txt | sed 's/^/    /'
log "a second run writes nothing new; state before and after: $(cat $X/op/state.json) / $(settle $RUN > /dev/null; cat $X/op/state.json)"
scontrol update JobId=$H StartTime=now; sleep 3
log "the job that waited for a begin time, now listed: site $(sprio -h -j $H -o %S | tr -d ' ') (the site's own 77 stays)"; scancel $H
log "an ordinary user cannot set it, not on their own job either: $(as $WHO "scontrol update JobId=$(squeue -h -n probe -u $WHO -o %i) SiteFactor=1 2>&1")"
O=$(squeue -h -n probe -u $WHO -o %i); scontrol hold $O
log "$WHO's probe held (sprio does not list it); reset:"; settle reset --state $X/op/state.json
scontrol release $O; sleep 5
log "after reset (user priority site)"; prio | tee $X/pR.txt | sed 's/^/    /'
R=$(sbatch --parsable --uid=$WHO -c $CPUS -J real -o /dev/null -D /tmp --wrap "sleep $SECS"); ended $R
log "the real job $R: $(sacct -X -n -j $R -o State%10,Elapsed,AllocTRES%30 | head -1)"
sshare -a -l -P > $X/s1.txt
log "after $WHO really used it: fair-share"; cut -d'|' -f1,2,5,8 $X/s1.txt | sed 's/^/    /'
log "B: usage real, no SiteFactor (user priority site)"; prio | tee $X/pB.txt | sed 's/^/    /'
python3 - $X <<'PY'
import sys
X = sys.argv[1]
def rd(f): return {l.split()[0]: [int(v) for v in l.split()[1:]] for l in open(X + "/" + f) if l.strip()}
p0, pA, pR, pB = rd("p0.txt"), rd("pA.txt"), rd("pR.txt"), rd("pB.txt")
moved = sum(pA[u][0] != p0[u][0] for u in pA)
same = set(pA) == set(pB) and all(pA[u][0] == pB[u][0] for u in pA)
back = all(pR[u] == [p0[u][0], 0] for u in pR)
for u in sorted(pA):
    print(f"    {u:8} before {p0[u][0]:>8}  A {pA[u][0]:>8} (site {pA[u][1]:>6})  after reset {pR[u][0]:>8}  B {pB[u][0]:>8}  {'SAME' if pA[u][0] == pB[u][0] else 'DIFFERENT'}")
print(f"    priorities the settled use moved: {moved} of {len(pA)}; reset put every one back: {back}")
print("    RESULT:", "MATCH: the SiteFactor the settling role writes gives the priorities real usage gives" if (pA and same and moved and back) else "MISMATCH")
PY
for j in $(squeue -h -n probe -o %i); do scancel $j; done
