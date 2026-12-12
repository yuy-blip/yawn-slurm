# slurm-settle

Makes the use of a shared model count in Slurm's fair-share priority, without changing Slurm's usage records and
without adding anything to Slurm. Without it the gateway records who used what, but the use costs nobody anything in
Slurm. License: GPL-2.0-or-later (see `COPYING`), because the fair-share calculation follows Slurm's code.

Status: in a test installation of Slurm 26.05.1 with slurmdbd (one node, three users, one run), the calculation
reproduces the fair-share values of `sshare`, and the job priorities after a run equal those after the same use as real
usage (`real_slurm_check/`). It has not been used in production.

## The idea

Slurm adds usage only to the owner of a running job. A shared model job serves many people, so their use never
reaches their fair-share factor. But usage only matters when it becomes the fair-share term of a job's priority,
and Slurm has a term a privileged user may set on any job, SiteFactor (`scontrol update JobId=... SiteFactor=N`):

    SiteFactor(user) = round(PriorityWeightFairshare * (F'(user) - F(user)))

where F is the fair-share factor from `sshare` and F' is the same with the service use added. The job's priority is
then what it would have been had the service use been ordinary job usage. Adding use to one person also changes the
rank of users who were behind them, so every user's jobs are written.

## Parts

| file | what it does |
|---|---|
| `settle.py run` | the settling role, on a schedule. At its observe stage (the default) it writes nothing into Slurm and shows the values it would write; at its write stage (`--stage write`) it writes the SiteFactor of the waiting jobs. Both write the facts the gateway reads (who may use each partition and how, the fair-share terms with the settled use, users' own model jobs, the stage and how the run went); the gateway serves the shared models only while it writes. |
| `settle.py reset` | sets the SiteFactor it wrote back to 0. Run it before removing the role. |
| `job_submit.lua` | optional, for slurmctld's `JobSubmitPlugins=lua`: gives a job, when it is submitted, the value the last run computed for its user and account (`settle.py run --table`), instead of from the next run. |
| `settle.py check` | reads sshare and slurmctld's records as a run does and compares its fair-share values with Slurm's own (read-only; prints counts, no names). |
| `real_slurm_check/` | the check on a test installation of Slurm: script and result. |

## Use with the gateway

Setup: step 7 of [Getting started](../../docs/getting-started.md#7-the-settling-role-slurm-administrator-once). Who
may run each stage, and `job_submit.lua`: [Slurm setup](../../docs/slurm-setup.md#the-settling-role). In short, every
minute, first as the gateway's account (observe), then from the schedule of an account that may update jobs (write):

    /opt/yawn/bin/python settle.py run [--stage write] --usage /path/to/llm/workdir/usage.json \
      --facts /var/lib/yawn/facts.json --state /var/lib/yawn/state.json [--table /var/lib/yawn-slurm/site_factor.txt]

and `"facts": "/var/lib/yawn/facts.json"` in the gateway's config. These paths are those of the write stage, run by
the user `yawnsettle` (an Operator in Slurm); `/var/lib/yawn` is not writable by `llm`, so at the observe stage use a
directory of `llm`'s own, as in Getting started. It needs the gateway's package to read what Slurm
says about users the same way the gateway does.

## What it writes, and when it does not

Where it writes:

- Only where the value changes, and only over 0 or a value it wrote itself (kept in `--state`): a SiteFactor your site
  sets is left alone. Except on a job whose priority an administrator set directly (`scontrol update Priority=`):
  `sprio` shows its SiteFactor as 0, so it is written there (the job's priority stays fixed; if the fixed priority is
  later taken off, a SiteFactor your site had given that job is gone).
- Only on jobs Slurm gives a priority now, the ones `sprio` lists: a job that is held or waits for a begin time or a
  dependency gets its value once it is eligible. A job that ran with its value and was requeued keeps being its own;
  `reset` sets running jobs back too.
- With `job_submit.lua`, the value the script gave a job counts as its own from the first time a run sees the job
  (from the last two tables, for any account of its user, since the owner may move a waiting job to another account);
  a SiteFactor your site gives a job at submission that happens to equal such a value is taken for its own at that
  one moment, and one on a job held from its submission until `reset` cannot be told apart. The table goes on the
  slurmctld host's own disk, readable by SlurmUser.
- If Slurm cannot write a job (it ended meanwhile), the others are still written, and the old and the new value both
  count as its own until the next run reads which one Slurm has.
- At its observe stage, nothing is written into Slurm (the values go to `values.json` and its output:
  [Slurm setup](../../docs/slurm-setup.md#the-two-stages)); it also reports how many jobs still hold a value an
  earlier write stage wrote (`reset` sets them back).

What it computes from:

- The use in the usage file is decayed from when the gateway wrote it to now, as Slurm decays usage (by
  1 - 0.693 / PriorityDecayHalfLife a second), so it keeps counting while the gateway is down.
- The fair-share is computed from `sshare -l -m` (an association for one partition is a user of its own in Fair Tree;
  a job in that partition gets that association's value; the children of an account with `Fairshare=parent` are put
  with those of its nearest ancestor that has not, as Fair Tree has them; sibling accounts with the same LevelFS are
  ranked one after the other, as Slurm's code does, not merged as its documentation says), with the shares from
  RawShares (each association's over its siblings', as Slurm divides them: NormShares prints six decimals), each
  association's usage taken from the finest of what Slurm prints: slurmctld's own record (`scontrol show assoc_mgr`,
  two decimals), or for a small usage its LevelFS (six decimals); sshare prints RawUsage cut to a whole number, while
  Slurm compares the exact usage (someone whose usage decayed below 1 ranks below someone with none).
- The record is the usage of now, while FairShare and LevelFS are of Slurm's last priority cycle: when the first
  reading does not give the FairShare Slurm shows, the usage from LevelFS alone (of that same cycle) is tried,
  siblings whose LevelFS prints alike put in the order of their records over their RawShares (the order Slurm gives
  them: usage over shares). When neither does, the values are left as they are until Slurm's next cycle (and so is
  their part in the gateway's order), and set back to 0 only if that lasts longer than two cycles.

When it writes nothing, sets the values it wrote back to 0, and exits with 1 (so cron mails `MAILTO`):

- Slurm's fair-share is not reproduced for longer than two priority cycles (another algorithm, or a change in a new
  version);
- what Slurm prints is not read (a column renamed, slurmctld's records missing: after an upgrade);
- `PriorityFlags` has `INCR_ONLY` (a waiting job's priority then never goes down for its user's own use, while a
  SiteFactor lowers it at once);
- a value it computes would be larger than `PriorityWeightFairshare` (no change in fair-share moves a priority more);
- the usage file is unreadable or not a regular file;
- the use in it exceeds what the gateway's own jobs could have used (their billing times their run, idle time
  included, from `sacct`, decayed as Slurm decays usage, times the highest UsageFactor of a user's QoS): a gateway
  taken over cannot book more than the time its jobs ran.

When Slurm cannot be asked at all (slurmdbd down: a command fails without refusing a field, or does not answer), it
stops and leaves the values as they are, writing nothing but the users' own jobs into the facts (read again from
slurmctld, so that one started meanwhile serves its user; the rest of the facts grow old). Until Slurm answers again,
new jobs get no settled value, the values kept do not decay, and the use stays in the usage file for the next run.

How each run went, unless it stopped (settled or why not, when the gateway last wrote the usage file, how many waiting
jobs carry a SiteFactor of the site's own), goes into the facts; `yawn-gateway --check` and the gateway's log say when
it did not settle or found the usage file old.

## Known limits

- Only Fair Tree (the default) is reproduced. `python3 settle.py check` shows whether it is; each
  run checks it too.
- Sibling accounts with exactly the same LevelFS are ranked in slurmctld's order, taken here as sshare's. The two
  differ only from when slurmctld reads the associations from slurmdbd (at its start, or when it connects later; it
  then takes slurmdbd's order, which for account names that mix cases or symbols can differ) until an association is
  next added or removed or has its shares or parent changed. Where the order shows in Slurm's fair-share, a run then
  does not reproduce it and sets its values back as above; where it does not (unused accounts or accounts with
  RawShares 0 that tie), the values can be wrong without notice. `check` guards only against what shows in the
  fair-share Slurm has now: the same holds if an upgrade changes how Slurm breaks ties.
- Slurm adds a running job's usage once per priority cycle, decayed for the whole cycle, and truncates the sum of the
  priority terms, while the SiteFactor is a whole number: the settled use differs from a job's by at most
  PriorityCalcPeriod x 0.693 / PriorityDecayHalfLife of it (about 3e-4 at 5 minutes and 7 days; in the first cycle
  after slurmctld was down, by the time it was down), and a priority by 1.
- A half-life of 0 (usage that does not decay) is not handled: a run says so and sets its values back (`--check`
  refuses it too).
- A user with associations in several accounts: the service use is booked to their default account in this
  cluster (as slurmctld has it: `scontrol show assoc_mgr`), the association the gateway takes their requests as.
- A job submitted between two runs has no settled SiteFactor until the next run, unless `job_submit.lua` is used.
- What the account that runs the write stage can do, who can book use through the usage file, and what the facts file
  shows: [SECURITY.md](../../SECURITY.md#the-settling-role-contribslurm-settle). If the write stage runs as a user of
  its own, keep that user for this alone.
