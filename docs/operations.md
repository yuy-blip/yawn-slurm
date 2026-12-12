# Operations

Checking that the gateway works, the files it keeps, and how to remove it.

## What the check reads

`yawn-gateway --check config.json` ([Getting started](getting-started.md#5-check-and-start), step 5) also writes
`note` lines for what to know. It reads Slurm's own settings (`scontrol show
config`, `sacctmgr show qos/assoc`, the partitions) and reports:

- where the shared jobs go: the place, preemptible by every other job on its GPUs by ending or requeueing it, counted
  in no limit that others share, paid for by an account right below root with `Fairshare=0`
  ([Slurm setup](slurm-setup.md));
- whether others may run jobs in that same place (the gateway then cancels a shared job for them);
- whether Slurm keeps an ended job long enough for the gateway to see how it ended (`MinJobAge`);
- whether use counts in Slurm (the half-life, no site_factor plugin, the settling role's stage and its facts written
  lately).

Where `PrivateData` hides other users' associations from the gateway's account, `--check` says which checks it could not
make, and the `sacctmgr` command with which an administrator can make them; where it hides their jobs, the counts say
they are only of the jobs it may see.

## Is it working?

- The gateway's log (its standard error):
  - `MODEL: submitted job N`, `MODEL: job N is ready at HOST:PORT`, and `MODEL: cancelled job N (why)` as jobs come
    and go;
  - `MODEL: job N ended before it was ready; no new job for Ns` for a model that cannot start;
  - `Slurm would not take the shared jobs' GPUs back at once (...)` while it starts no shared job;
  - `the settling role did not settle at its last run: ...` (and `... settles again`);
  - `who may use the models: ...; keeping what was read before` when the facts cannot be read;
  - `squeue failed (...)` when Slurm does not answer;
  - a line with `Traceback` is an error of the gateway's own.
- `usage.json` in its working directory is saved every 6 polls (30 s by default), with the time (`"t"`) in it, also
  when nothing was used: an old one means the gateway is not running there.
- The facts file holds when the settling role last ran and whether it settled: `python3 -c 'import json,time;
  s = json.load(open("/var/lib/yawn/facts.json"))["settled"]; print(time.ctime(s["t"]), s.get("why") or "settled")'`.
- What the settled use adds to each waiting job's priority is the `SITE` column of `sprio -o "%.15i %.8u %.10Y %.10F
  %.10S"` (`llm-key --usage` shows a user their own use).

## Files in the working directory

- `ledger.jsonl`: one line per request: the user, the model, how long, how it ended, the GPU time charged, the places
  it took, when its first line came.
- `usage.json`: each user's share of the busy GPU time.
- `keys.json` and `job.secret`: see [SECURITY.md](../SECURITY.md).
- `own_marks.txt`: the job each `llm-up` mark first registered for, so that a token read from one job serves no other
  ([SECURITY.md](../SECURITY.md)).
  - Keep it with `job.secret`, in backups and when the gateway moves. Without it, the gateway starts with none, and
    every token of a job that ran before is bound to no job.
  - It grows by a line of about 40 bytes for each own job, and is read at the start (a million lines add about 3 s
    and 300 MB).
  - A job id Slurm gives out again (after `MaxJobId`, or once its state is made anew) counts as a new job for another
    user; for the same user it is taken for the job recorded, and the new job is refused: its user starts it again,
    with another id.
  - If a line cannot be read, the gateway does not start and names it: correct or remove that line.

## Known limits

- A request running when Slurm stops the shared job gets the server's `--shutdown-timeout` (at most KillWait minus 5 s)
  to finish; a longer one is cut.
- A job that answered and then stops answering (a cut network, a server that no longer answers its health check) is
  cancelled once it has not served for `start_timeout_s` (30 minutes by default) with no request sent to it, and the
  next request starts a new one; until then requests are told the model is loading. A server that answers its health
  check but hangs while generating is not seen: requests to it wait for `backend_timeout_s`.
- Workers report to the gateway on its one TCP address, within `max_connections`: when clients hold every connection,
  a job's reports can be refused and the job taken for gone.
- A user's own job keeps their requests while Slurm runs it, rather than sending them to the shared one, which would
  charge them twice: while it loads they wait for it, and while it does not answer they get a `503` that names it. If
  the settling role stops, an own job that ended without its worker saying so keeps them until the gateway learns from
  Slurm that it ended.

## Maintenance

Before a maintenance reservation, `scancel -u llm` ends the shared jobs; the next request after it starts one.

## Removing it

1. Stop the gateway (the model's jobs go on running) and cancel them: `scancel -u llm`.
2. If you used `job_submit.lua`: take `lua` out of `JobSubmitPlugins` and restart slurmctld (with `lua` still listed
   and the script gone, slurmctld does not start), then remove the script; if you merged it into your own script,
   remove that part instead.
3. Stop the settling role's schedule. If it reached its write stage, then, as the account that ran it:
   `/opt/yawn/bin/python /opt/yawn-src/contrib/slurm-settle/settle.py reset --state /var/lib/yawn/state.json` (add
   `--table /var/lib/yawn-slurm/site_factor.txt` if you used one): the SiteFactor it wrote goes back to 0, also on
   running jobs, so that one requeued later does not keep it.
4. `sacctmgr remove user llm` and `sacctmgr remove account llm` (Slurm refuses while a job of theirs is still there),
   and the settling role's user if you made one (`yawnsettle` in Getting started), from Slurm and from the system.
   The place the shared jobs used was the site's own: nothing to remove there.
5. Remove `/var/lib/yawn` (and `/var/lib/yawn-slurm`), the links in `/usr/local/bin`, `/opt/yawn` and `/opt/yawn-src`.

Only a change you made to `slurm.conf` needs undoing with a reconfigure.
