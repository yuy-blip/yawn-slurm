# Slurm setup

Reference for a Slurm administrator: what the gateway needs from Slurm, why, and what it costs other users. The
commands to run are in [Getting started](getting-started.md), steps 3 and 7; `yawn-gateway --check` prints those your
cluster still needs.

## The place for the shared jobs

A shared job must never be ahead of anyone. Jobs of a higher QoS or partition tier preempt it as soon as they need
its GPUs, which Slurm does also when the gateway is broken. For another user's job in the same place, the gateway
cancels the shared job; if the gateway is broken, the shared job's time limit bounds that job's wait (see below). The
gateway uses a place the site already has, one that fits how Slurm preempts there:

- Where Slurm preempts by QoS (`PreemptType=preempt/qos`): a QoS that
  - is listed in the `Preempt` of every other QoS that may run on the models' GPUs, and lists none itself;
  - has its jobs ended or requeued when preempted (its `PreemptMode`, or the cluster's: `REQUEUE` or `CANCEL`; a
    suspended job keeps its GPU);
  - has no `GraceTime` and no `PreemptExemptTime` (its own, that of the partition's QoS, or the cluster's).

  Many sites have one already, for standby or idle jobs.
- Where Slurm preempts by partition priority (`PreemptType=preempt/partition_prio`): a partition
  - whose `PriorityTier` is below that of every other partition on its nodes;
  - with `PreemptMode` `REQUEUE` or `CANCEL` and no `GraceTime`;
  - whose nodes include nodes of each model's partition (a shared job goes to this partition, not to its job script's
    partition).

`--check` reads the settings and looks for the place among those the gateway's account may use:

- one fits: it is used;
- several fit: `--check` names them, and the config's `"place"` names the one to use;
- none fits: `--check` says why each does not, and prints only the commands needed: the line that lets the gateway's
  account use a place that fits, or, where the cluster has none, the lightest way to make one (a QoS that the others
  may preempt, or a partition below the others), which changes no other job's preemption;
- Slurm preempts no job at all: no place leaves the rest of the cluster as it is. `--check` says so, and what each way
  to add preemption would change for everyone (which QoS would then preempt whose jobs, with how many run now). Until
  then the gateway starts no shared job; users' own copies from `llm-up` still serve them.

If a partition lists `AllowAccounts` or `AllowGroups`, they must let in `llm`'s account and group (`--check` reports
this).

## The gateway's account

The time the shared jobs hold GPUs, idle or not, is paid by `llm`'s account, as Slurm charges any job, and by no real
user. Users pay for what they used through the settling role, and would pay twice otherwise. With `Fairshare=0`,
that account ranks below every user in fair-share whatever it uses. As it is right below root, its use moves no one
else's rank (Fair Tree compares an account with its siblings by their shares over their use). Another user in that account would rank below everyone with it.

The limits on `llm`'s association (`GrpTRES`, `MaxJobs`) bound what it can hold. Its jobs cost its own priority only,
which is the lowest anyway. Set the limits to what the models need: each model's jobs, and the extra jobs the gateway
asks for while requests wait, count toward them. A job the limits hold back waits in the queue, and a request for it is
told Slurm's reason.

## How shared jobs are submitted

The gateway submits each shared job to the place with:

- `--nice=2147483645`, the largest nice a user may give. Its priority is then 1, so it waits behind every other job,
  also within the place, and a job that must have the higher priority to preempt it has it. While it waits for a GPU,
  Slurm puts it behind every waiting job that can preempt it before it compares priorities.
- a time limit, `shared_time_limit_min` (60 minutes by default). A shared job runs that long at most, and the next
  request starts a new one, which loads the model again (with a model that loads in 3 minutes, about 5% of the hour).
  Shorter: others in the place wait less if the gateway breaks. Longer: the model reloads less often. Slurm starts no
  job that would run into a reservation (one for maintenance, for example), so a shared job waits that long before one.
- `--no-requeue`, so a job Slurm stops ends, and the next request starts a new one at once. A requeued job may not
  start again for about two minutes, even on a free GPU.
- `--export=ALL` and a `--comment`; see [What the gateway assumes](getting-started.md#what-the-gateway-assumes).

Slurm never preempts within one QoS, or between partitions of one tier. So:

- Where other users' jobs may run in the same place, the gateway cancels a running shared job when one of theirs that
  asks for GPUs waits there for a node it could use. It sees such jobs at each poll, in every partition. For each such
  job it cancels one shared job at a time, and the next only once the last has left Slurm. Requests already running
  get the server's `--shutdown-timeout`. It starts no new job of that model while the job waits. If the gateway is
  broken, they wait for the shared job's time limit at most. Where `PrivateData=jobs` hides their jobs from the
  gateway's account, only the time limit bounds their wait.
- The shared jobs of all models share one place, and all have priority 1, so among themselves Slurm starts them in
  the order they were submitted. When one model's job waits in the queue, the gateway cancels another model's job if
  no request for it is in the gateway: one on a node of the waiting job's partition when Slurm says it waits for nodes,
  one on any node otherwise. It does not do this while Slurm is sure not to start the waiting job yet (its begin time,
  a dependency, a hold, the partition's limits or state).

## What the shared jobs cost others

- A job that needs a shared job's GPU waits for it to stop, as for any job Slurm stops: requests running in it get the
  server's `--shutdown-timeout` to finish, which the job script sets to at most KillWait minus 5 s (see
  [`examples/model.sbatch`](../examples/model.sbatch)), so they get what any job gets.
- The users' own QoS are left as they are. A request that does not say how long uses spare time and takes only its
  order and its rate from its user's lowest QoS, so a `GraceTime` there changes nothing for it.
- `llm`'s association is the one thing the shared job costs others while it is idle. Slurm's fair-share factor is a
  user's rank over the number of user associations, so one more association, below everyone, narrows the differences
  between users' fair-share terms to n/(n+1) of what they were with n users (0.83 with 5, 0.98 with 50), idle or not,
  and with it their weight against the other terms of the priority. Multiplying `PriorityWeightFairshare` by (n+1)/n
  gives that weight back exactly.

## Other Slurm settings

- No `INCR_ONLY` in `PriorityFlags`: with it a waiting job's priority never goes down, so the same use would count one
  way in a user's own jobs and another when settled.
- No `PreemptParameters=min_exempt_priority=0`: the shared job's priority, 1, would be above it.
- No group limit that others are held to may count the shared job: neither the place's own, nor that of the
  partition's QoS, nor those of the accounts above `llm`'s. A job such a limit holds back waits, and does not preempt.
- Associations for a model's partition alone are not supported: a user's use is the job of their default account's
  association.
- `MinJobAge` above `KillWait` plus the gateway's `poll_s` (`MinJobAge` is 300 s by default), so that Slurm keeps an
  ended job long enough for the gateway to see how it ended.

## The settling role

A request costs its share of the time it kept the shared job busy, at the billing Slurm gives that job (read from
Slurm), as the same time in the user's own job would. Recording it is not enough: it must reach the user's priority,
or the shared model is free. Slurm has no way to add usage from outside, but a privileged user may set a job's
SiteFactor, a term of its priority (`scontrol update JobId=... SiteFactor=N`; see scontrol(1)). The settling role
([`contrib/slurm-settle`](../contrib/slurm-settle), `settle.py run`) computes, from `sshare`, the fair-share each user
would have with their service use added, and writes the difference into the SiteFactor of their waiting jobs. Nothing
is added to Slurm, so nothing is rebuilt when Slurm is upgraded. What it writes, and when it writes nothing, is in
[its README](../contrib/slurm-settle/README.md).

It also writes the facts the gateway needs about everyone: who may use each model and how Slurm would take their job
there, the fair-share terms (with the settled use), and the running jobs users serve a model from themselves. So the
gateway stays an ordinary user, and the site's `PrivateData` stays as it is. Requests that wait for a slot go in the
order Slurm would start the users' jobs in their lowest QoS (a QoS that can preempt the other's first, then the
priority: QoS, association, fair-share with the settled use, and age), read from those facts. The gateway decays usage
with Slurm's `PriorityDecayHalfLife`. `--check` reports the half-life, that no site_factor plugin is set, the stage, and
whether the facts were written lately.

### The two stages

- **Observe** (the default) writes nothing into Slurm. It writes the values it would write, with how many waiting jobs
  each would change, to `values.json` beside its state (readable by its own account only: it names users and accounts)
  and to its output, and writes the facts for the gateway. It needs no privilege: the gateway's account can run it
  where Slurm shows that account everyone's usage and jobs (`PrivateData` without `usage`, `jobs`, `users`,
  `accounts`); otherwise an administrator's account runs it.
- **Write** (`--stage write`) does the same and writes the values. Only an account that may update jobs can (an
  Administrator or Operator in Slurm, SlurmUser, or root). Getting started makes a user of its own for it,
  `yawnsettle`, with `AdminLevel=Operator` and no account. `sacctmgr add user` needs an account or a wckey; a wckey
  adds no association (`sshare` does not list the user) and needs no `TrackWCKey`. An account your site already has
  for this, or root, also works.

While the settling role is at its observe stage, is not set up, or has set the values it wrote back to 0, the use of
the shared models would count in nobody's priority. The gateway then sends them no request that does not say how long
(the reply is a `503` that says why and names `llm-up`, whose jobs still serve their users), and `--check` and
`llm-key --usage` say so.

### Setting up the write stage

- Its output directory must be readable and not writable by the gateway: a writable state file would let the gateway
  forge which values are the role's own. Getting started uses `/var/lib/yawn`, owned by `yawnsettle`, group `llm`,
  mode 2750.
- The account that runs it reads the gateway's `usage.json`, which the gateway writes readable by its group in its
  working directory: let the group enter that directory and those above it. `yawnsettle` is in the group `llm` for
  this.
- Give the cron job the `PATH` (and `SLURM_CONF`, if you set one) your Slurm commands need, and `MAILTO` for when a run
  fails. `HOME=/` because some cron daemons do not run a job whose user's home they cannot enter.
  `/opt/yawn/bin/python` is the Python 3.8 or later the gateway was installed with, where `python3` may be older.
- It runs `/opt/yawn-src` and `/opt/yawn` with its privilege: keep them owned by root and not writable by
  `yawnsettle` or `llm`.
- To go back to the observe stage, first run `settle.py reset --state /var/lib/yawn/state.json` as that account: the
  values the write stage wrote stay in Slurm until then (an observe run with that state says how many jobs hold one).

### Large sites

Each run reads every association's fair-share (`sshare -a`) and slurmctld's records of them (`scontrol show
assoc_mgr`), every waiting job (`squeue`, `sprio`), the associations and QoS (`sacctmgr`) and the gateway's own jobs
(`sacct`), and writes the SiteFactor that changed. On a large site, run it once every `PriorityCalcPeriod` (5 minutes
by default) instead of every minute: the settled use then reaches a waiting job up to that much later, and nothing
else changes (with `job_submit.lua`, below, a new job gets the last values when it is submitted). A run that finds the
previous one still going does nothing.

If slurmctld limits RPC rates (`rl_enable` in `SlurmctldParameters`: by default 30 requests at once, then 2 a second,
per user; beyond that a command waits a second and tries again), a run by an account the limit covers takes longer:
it sends about a dozen requests to read, and one for each waiting job whose SiteFactor changes (`scontrol update`
sends one for each job of its list). Raise `rl_bucket_size` or `rl_refill_rate`, or run it less often; SlurmUser and
root are not limited. `--check` notes it.

### Optional: `job_submit.lua`

A job submitted between two runs has no settled SiteFactor until the next run. `contrib/slurm-settle/job_submit.lua`
closes that gap for new jobs: it gives a job, when it is submitted, the value the last run computed for its user and
account, and the settling role takes that value as its own from the first time it sees the job.

- It needs slurmctld's `JobSubmitPlugins=lua` (a restart) and a table the run writes with `--table` (at the write
  stage). slurmctld reads the table while it holds its locks, so keep it on the slurmctld host's own disk, in a
  directory SlurmUser can read (for example `install -d -o yawnsettle -m 755 /var/lib/yawn-slurm`, and
  `--table /var/lib/yawn-slurm/site_factor.txt`, the path the script names).
- So run the settling role on the slurmctld host (with `/opt/yawn-src` and `/opt/yawn` there too, as in step 1 of
  Getting started), where it must also read the gateway's `usage.json` and write facts the gateway reads: put the
  gateway's working directory and `/var/lib/yawn` on a filesystem both hosts see, or run the gateway on that host if
  users can log in there to get their keys.
- With a backup slurmctld, copy the table to its host after each run. Run one settling role, not one per host: two
  would hold different tables.
- If the script cannot read the table, slurmctld's log says so once. Merge it into your own `job_submit.lua` if you
  have one.
- After a Slurm upgrade, check that a new job gets its value: as a user with a value in the table, submit a job that
  waits and that Slurm gives a priority (to a partition whose nodes are all busy or down; not held, and with no begin
  time or dependency, which `sprio` does not show), and look at `sprio -j JOBID -o %S`. The script relies on how
  `job_submit/lua` stores the value.

### Without a settling role

The gateway reads the facts itself, every 12 polls. It then needs to see other users' jobs, usage and associations
(`PrivateData` without `jobs`, `usage`, `users`, `accounts`), so that users' own jobs from `llm-up` serve them. The
shared models take no request that does not say how long. `--check` says so.
