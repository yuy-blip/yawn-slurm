# Getting started

This is the shortest path from nothing to a first answer. Reference material is in separate pages:
[Slurm setup](slurm-setup.md), [Configuration](configuration.md), [Using it](using.md),
[Operations](operations.md) (checks, logs, removal) and [Upgrading](upgrading.md).

You need:

- a Slurm cluster with accounting (slurmdbd) and `PriorityType=priority/multifactor` with Fair Tree (the default);
- Python 3.8 or later;
- an account that will own the model's jobs, called `llm` here.

The gateway is one Python package that uses only the standard library and no database. It runs on any host that can
run `sbatch` (a login node, for example), as the ordinary user `llm`: it needs no GPU and no root. Root installs it
(step 1); a Slurm administrator sets up the account (step 3) and the settling role (step 7) once.

## 1. Install (root)

On a filesystem the compute nodes share, because the job runs a small part of the package. `/opt` is used below; at
many sites `/opt` is local to each node, so use your shared path instead, and the same path in every later step.

```bash
git clone https://github.com/yuy-blip/yawn-slurm /opt/yawn-src
python3 -m venv /opt/yawn && /opt/yawn/bin/pip install /opt/yawn-src    # python3 3.8 or later (RHEL 8: python3.9); Debian, Ubuntu: apt install python3-venv first
ln -s /opt/yawn/bin/llm-key /opt/yawn/bin/llm-up /usr/local/bin/
```

There are no dependencies. A venv is used because recent distributions refuse `pip install` into their own Python.
The venv uses the Python it was made from, so the nodes need that Python at the same path. The links give users their
two commands. Keep `/opt/yawn-src`, `/opt/yawn` and the Python the venv was made from where only root can write: the
settling role (step 7) runs them. To upgrade, see [Upgrading](upgrading.md).

## 2. The job script

Copy [`examples/model.sbatch`](../examples/model.sbatch) to a place only root can write, for example
`/etc/yawn/model.sbatch`, and edit the lines marked `EDIT`: the partition, the GPU request, how the model server is
started at your site, and the Python that runs the worker (`/opt/yawn/bin/python`).

- Users' own jobs (`llm-up`) run this script as the user. Let users read it, and enter its directory and the
  directories above it. `llm-up` does not run a script that anyone other than root (or that user) could change, and
  `--check` reports this.
- The last line starts the server through `yawn_slurm.worker`. The worker puts the server on a private Unix socket,
  lets only the gateway through, and tells the gateway where the job is, so there are no hosts or ports to configure.
- That line must have `--max-num-seqs` and `--scheduling-policy priority`. Without both, the gateway starts no shared
  job of the model. See [Configuration: the job script](configuration.md#the-job-script).

## 3. The gateway's account and the place (Slurm administrator, once)

The shared jobs run in a place the site already has: a QoS (where Slurm preempts by QoS) or a partition (where it
preempts by partition priority) that every other job on those GPUs can preempt. `--check` (step 5) finds it. Where
such a place exists, nothing new is added to Slurm; the administrator only creates the gateway's account:

```bash
sacctmgr add account llm parent=root fairshare=0      # right below root, Fairshare 0: it pays for the shared jobs' time
sacctmgr add user llm account=llm
```

No restart is needed; removing them undoes it. Then:

- If `--check` says the account may not use the place, it prints the one command that lets it: `sacctmgr modify user
  llm set qos+=PLACE` for a QoS, or `AllowAccounts` in `slurm.conf` and `scontrol reconfigure` for a partition.
- Set limits on what the shared models may hold, for example
  `sacctmgr modify user llm set GrpTRES=gres/gpu=4 MaxJobs=4`.
- Give `llm` no login, and keep no other user in its account.

Where no place fits, `--check` prints the lightest way to make one; where Slurm preempts no job, it says what each way
to add preemption would change for everyone, and the gateway starts no shared job. The conditions
on the place, the reasons for the account settings and what the shared jobs cost other users are in
[Slurm setup](slurm-setup.md).

## 4. The config

```json
{
  "listen": "192.0.2.10:8080",
  "key_socket": "/run/yawn/key.sock",
  "models": {
    "Qwen/Qwen2.5-7B-Instruct": {"sbatch": "/etc/yawn/model.sbatch"}
  }
}
```

[Configuration](configuration.md) describes these keys and every option. Run the gateway in a directory of the `llm`
account; [SECURITY.md](../SECURITY.md) says where that directory should be.

## 5. Check and start

As `llm`:

```bash
/opt/yawn/bin/yawn-gateway --check config.json    # says what it would do and what is missing
/opt/yawn/bin/yawn-gateway config.json
```

`--check`, run as the gateway's account, changes nothing. It reports every setting the gateway rests on as `ok` or
`ERROR` with why, and lines that start with `do` are the commands an administrator would run for what is missing, and
only those ([what it reads](operations.md#what-the-check-reads)). Until the settling role (step 7) writes its
values, `--check` reports that the shared models are not open; that is expected at this point.

To keep the gateway running, use [`examples/yawn-gateway.service`](../examples/yawn-gateway.service) (installed by
root); it also creates `/run/yawn` for the key socket. Without root, put the socket in a directory of the `llm`
account that others can enter but not write to, and have users set `YAWN_SOCKET` to it.

## 6. First request

A user, on the host where the gateway runs:

```bash
export OPENAI_API_KEY=$(llm-key)
export OPENAI_BASE_URL=http://192.0.2.10:8080/v1
curl $OPENAI_BASE_URL/chat/completions -H "Authorization: Bearer $OPENAI_API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"model": "Qwen/Qwen2.5-7B-Instruct", "messages": [{"role": "user", "content": "hello"}]}'
```

Until step 7 reaches its write stage, this request gets `503 model_paused`; a user can still run their own copy
with `llm-up MODEL --time T`. Once the shared models are open, the first request starts the job and waits while the
model loads. What each reply means, client settings and `llm-up`: [Using it](using.md).

## 7. The settling role (Slurm administrator, once)

The gateway records each user's use, but Slurm has no way to add usage from outside. The settling role
([`contrib/slurm-settle`](../contrib/slurm-settle)) runs on a schedule and writes each user's share into the
SiteFactor of their waiting jobs, so that their priority is what the same use in their own jobs would have given.
It starts at an observe stage that writes nothing into Slurm. While it is not writing, the shared models take no
request that does not say how long.

1. Observe stage, as `llm`, from its crontab (`crontab -e` as `llm`; runs no further apart than
   `PriorityCalcPeriod`), with a directory of its own for its output:
   ```
   PATH=/usr/bin:/bin:/usr/local/bin
   * * * * *  /opt/yawn/bin/python /opt/yawn-src/contrib/slurm-settle/settle.py run --usage /path/to/llm/workdir/usage.json --facts /path/to/llm/settle/facts.json --state /path/to/llm/settle/state.json
   ```
   Add `"facts": "/path/to/llm/settle/facts.json"` to the gateway's config and restart it. `--check` then reports the
   stage. Compare the values it would write (in `values.json` and its output) with what `sprio` shows, for days or
   weeks.
2. Write stage, once the values look right, run by a user of its own that may update jobs: a Slurm Operator with no
   account, so it adds no association. As root, in this order:
   ```bash
   useradd --system --no-create-home --shell /usr/sbin/nologin --groups llm yawnsettle
   sacctmgr add user yawnsettle wckey=yawn adminlevel=Operator    # a wckey instead of an account
   install -d -o yawnsettle -g llm -m 2750 /var/lib/yawn
   ```
   and in `/etc/cron.d/yawn-settle`:
   ```
   PATH=/usr/bin:/bin:/usr/local/bin
   HOME=/
   MAILTO=root
   * * * * *  yawnsettle  /opt/yawn/bin/python /opt/yawn-src/contrib/slurm-settle/settle.py run --stage write --usage /path/to/llm/workdir/usage.json --facts /var/lib/yawn/facts.json --state /var/lib/yawn/state.json
   ```
   Then remove `llm`'s crontab line, set `"facts": "/var/lib/yawn/facts.json"` in the gateway's config, and restart
   the gateway. Root also works: `root` in place of `yawnsettle` in the cron line and in `install -o`.

Who may run each stage, why the directory is set up this way, going back to the observe stage, large sites, the
optional `job_submit.lua`, and what happens without a settling role:
[Slurm setup: the settling role](slurm-setup.md#the-settling-role). What it writes and when it stops:
[contrib/slurm-settle](../contrib/slurm-settle/README.md).

## What the gateway assumes

- Jobs can reach the gateway's address, and the gateway can reach the compute nodes on the port the worker opens.
- `sbatch` passes the environment to the job (the gateway asks for it with `--export=ALL`), and the Slurm commands
  are found on `PATH`.
- The Slurm settings of step 3 stay as they are. The gateway reads them again every minute. If a QoS added later
  cannot preempt the place (or a partition added on its nodes is not above it, or another check stops holding), it
  sends no request to the shared model and starts no shared job until they hold again, and says why (`--check` too).
  Give a new QoS the place in its `Preempt` list, as for any standby QoS.
- Slurm keeps the comment the gateway gives a shared job (`--comment`): the job's token is made from it, and a
  restarted gateway reads it back from `squeue`. If a `job_submit` plugin changes it, the gateway says so in its log at
  the first job; after a restart, the worker of a shared job that is running cannot register, and the job is cancelled
  after `start_timeout_s` (then no new one for `retry_after_failure_s`, as after a failure). Leave the comment of the
  gateway's account's jobs as it is.
- Users have accounts on the host where the gateway runs. That is how they get a key.
- The model server speaks the OpenAI API and can listen on a Unix socket (vLLM: `--uds`). For others, see the
  comment in the job script.
