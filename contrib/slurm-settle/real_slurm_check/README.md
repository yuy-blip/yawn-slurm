# Ground truth inside a real Slurm

Purpose: verify that the SiteFactor the settling role writes (`settle.py run`) gives the priorities that the same use
gives once it is real usage, with nothing added to Slurm.

Setup (a test installation built from source, run as root since jobs are submitted with `--uid`): Slurm 26.05.1,
slurmdbd + MariaDB, one node with 4 CPUs, priority/multifactor with PriorityWeightFairshare=10000, Fair Tree (the
default),
PriorityCalcPeriod=1, `TRESBillingWeights=CPU=2`, no site_factor plugin. Users alice and bob in account `hpc`, dave in
`labx`; the service account's user `llm` in `service`; the settling role's user, made as docs/slurm-setup.md (The two stages)
describes it (`AdminLevel=Operator`, a wckey and no account, so no association).

`ground_truth.sh`:

1. runs a job of the service account's user (the use reaches users through such a job, and the settling role books
   no more use than those jobs could have had);
2. submits one probe job per user to a partition that is DOWN: they wait eligible, so Slurm gives them a priority and
   `sprio` lists them. One more probe waits for a begin time with a SiteFactor of 77 set by root, as a site's own;
3. writes a usage file that says WHO used CPUS × SECS × the billing of one CPU, and runs `settle.py run --stage write` as
   the Operator user (A), then a second time;
4. checks that the probe waiting for a begin time kept its 77, that an ordinary user cannot set a SiteFactor, and that
   `settle.py reset` sets back what it wrote, also on a probe held at that moment;
5. lets WHO really run the same job (B) and compares the probes' priorities.

Run with `X=/scratch OP=yawnsettle SVC=llm NODE=vm USERS="alice bob dave" WHO=alice CPUS=4 SECS=300 BILL=2` (WHO: the
one of alice and bob with less usage, so that the use moves them behind the other).

Result: for all three probes the priority after the settling role's run (A) equals the priority after the same use
was real (B), and `settle.py reset` put every one back. The fair-share recomputed outside Slurm matched `sshare` for
every association. The probe waiting for a begin time kept the site's 77; an ordinary user was refused
("Access/permission denied"); a second run wrote nothing new. alice's real job ran 5 min 1 s with billing 8, and
Slurm added 2406 to her usage.

| user | before | A (SiteFactor, usage unchanged) | after reset | B (real usage, no SiteFactor) |
|---|---|---|---|---|
| alice | 1004000 | 1002000 (SiteFactor -2000) | 1004000 | 1002000 |
| bob | 1002000 | 1004000 (SiteFactor 2000) | 1002000 | 1004000 |
| dave | 1006000 | 1006000 (SiteFactor 0) | 1006000 | 1006000 |

The priorities include the QoS term (PriorityWeightQOS=1000000); alice and bob share account `hpc`, so alice's use
moves bob ahead of her.

Notes: Fair Tree ranks, so WHO's use must change their rank for the check to say anything; the script requires A to
differ from before. `scontrol show job` does not print SiteFactor, and `squeue --json` needs Slurm built with JSON
support, so values are read with `sprio`, which lists only jobs Slurm gives a priority (not held ones, nor those
waiting for a begin time). Jobs submitted with `--uid` need a working directory that user can access.
