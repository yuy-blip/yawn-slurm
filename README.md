<h1 align="center">YAWN</h1>

<h3 align="center">
One shared LLM for everyone on your Slurm cluster, run as a Slurm job in the lowest place the site has.
</h3>

<p align="center">
| <a href="https://github.com/yuy-blip/yawn-slurm/blob/main/docs/design.md"><b>How it works</b></a> | <a href="https://github.com/yuy-blip/yawn-slurm/blob/main/docs/getting-started.md"><b>Getting started</b></a> | <a href="https://github.com/yuy-blip/yawn-slurm/tree/main/examples"><b>Examples</b></a> | <a href="https://github.com/yuy-blip/yawn-slurm/blob/main/SECURITY.md"><b>Security</b></a> |
</p>

<p align="center">
<a href="https://github.com/yuy-blip/yawn-slurm/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/yuy-blip/yawn-slurm/actions/workflows/tests.yml/badge.svg"></a>
<a href="https://github.com/yuy-blip/yawn-slurm/blob/main/LICENSE"><img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
<img alt="python: 3.8+" src="https://img.shields.io/badge/python-3.8%2B-blue">
</p>

---

YAWN is a small gateway that gives the users of a Slurm cluster an OpenAI-compatible endpoint. The model server (for
example vLLM) runs as an ordinary Slurm job, which the gateway submits when a request comes. A job of a higher QoS or
partition tier that needs the GPU preempts it (running requests get up to KillWait to finish); for another user's job
in the same place, the gateway cancels it. Which job gets a GPU stays Slurm's decision.

```
user --(key from llm-key)--> gateway --sbatch--> shared Slurm job: worker -> model server
                                                  (in the lowest place the site has;
                                                   other jobs on those GPUs preempt it, or
                                                   the gateway cancels it for them)
```

It is for sites where a shared LLM holds a GPU all day but is used a few hours, where users start their own copies
of the same model, or where a shared LLM runs under one service account and nobody can tell who used how much.

- Each user gets their own key, and each request is charged to that user's Slurm fair-share at the rate of a job in
  their lowest QoS.
- When requests wait, the next one goes to the user whose job Slurm would start first.
- Work that must not be stopped runs as the user's own job of the same model: `llm-up MODEL --time 2:00:00`.

It does not limit use or GPU-hour budgets. On a full cluster the shared model waits behind every job. Only Fair
Tree fair-share is supported ([full list](https://github.com/yuy-blip/yawn-slurm/blob/main/docs/design.md#what-it-gives-up)).

## What a site must do

1. Have Slurm preempt jobs (by QoS or by partition priority) and have a place for the shared jobs that every other
   job on those GPUs can preempt, such as a standby QoS. `yawn-gateway --check` finds it. Where such a place exists,
   nothing new is added to Slurm.
2. Create the gateway's account right below root with no shares:
   ```bash
   sacctmgr add account llm parent=root fairshare=0
   sacctmgr add user llm account=llm
   ```
   If the account may not yet use the place, `--check` prints the one command that lets it.
3. Run the settling role ([`contrib/slurm-settle`](https://github.com/yuy-blip/yawn-slurm/tree/main/contrib/slurm-settle)) on a schedule, so that use counts in
   Slurm's priorities. Until it writes, the shared models refuse requests that do not say how long.

Where no place fits, `--check` prints the lightest way to make one; where Slurm preempts no job, it says what each way
to add preemption would change for everyone.

## Shortest install

As root, on a filesystem the compute nodes share:

```bash
git clone https://github.com/yuy-blip/yawn-slurm /opt/yawn-src
python3 -m venv /opt/yawn && /opt/yawn/bin/pip install /opt/yawn-src    # Python 3.8 or later
ln -s /opt/yawn/bin/llm-key /opt/yawn/bin/llm-up /usr/local/bin/
```

As the gateway's account, with an edited [`examples/config.json`](https://github.com/yuy-blip/yawn-slurm/blob/main/examples/config.json):

```bash
/opt/yawn/bin/yawn-gateway --check config.json    # says what it would do and what is missing
/opt/yawn/bin/yawn-gateway config.json
```

Job script, settling role: [Getting started](https://github.com/yuy-blip/yawn-slurm/blob/main/docs/getting-started.md).

## Documentation

[Getting started](https://github.com/yuy-blip/yawn-slurm/blob/main/docs/getting-started.md), [Using it](https://github.com/yuy-blip/yawn-slurm/blob/main/docs/using.md) (keys, errors, `llm-up`),
[Slurm setup](https://github.com/yuy-blip/yawn-slurm/blob/main/docs/slurm-setup.md), [Configuration](https://github.com/yuy-blip/yawn-slurm/blob/main/docs/configuration.md), [Operations](https://github.com/yuy-blip/yawn-slurm/blob/main/docs/operations.md),
[Upgrading](https://github.com/yuy-blip/yawn-slurm/blob/main/docs/upgrading.md), [Design](https://github.com/yuy-blip/yawn-slurm/blob/main/docs/design.md), [Security](https://github.com/yuy-blip/yawn-slurm/blob/main/SECURITY.md).

## Status

Alpha. Tested against a stand-in Slurm and model server (CI: Python 3.8, 3.10, 3.12, 3.13) and on a one-node real
Slurm with GPUs that do not exist; not yet on real GPUs or in production ([details](https://github.com/yuy-blip/yawn-slurm/blob/main/docs/design.md#what-has-been-tested)). Read
[SECURITY.md](https://github.com/yuy-blip/yawn-slurm/blob/main/SECURITY.md) before opening it to users.

## Contributing and license

See [CONTRIBUTING.md](https://github.com/yuy-blip/yawn-slurm/blob/main/CONTRIBUTING.md). Apache-2.0. The settling role in [`contrib/slurm-settle`](https://github.com/yuy-blip/yawn-slurm/tree/main/contrib/slurm-settle)
follows Slurm's fair-share code and is GPL-2.0-or-later, like Slurm; see [NOTICE](https://github.com/yuy-blip/yawn-slurm/blob/main/NOTICE).

Slurm is a registered trademark of SchedMD LLC. This project is not affiliated with or endorsed by SchedMD.
