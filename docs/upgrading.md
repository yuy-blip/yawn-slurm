# Upgrading

To upgrade, as root:

```bash
git -C /opt/yawn-src pull && /opt/yawn/bin/pip install /opt/yawn-src
```

then restart the gateway.

The sections below apply only when upgrading from an earlier version that worked differently.

## From a version whose Python package was `yawn`

The package is now `yawn_slurm`, so that it does not overwrite another project's `yawn` in the same environment; the
distribution `yawn-slurm` and the commands keep their names. `pip install` removes `yawn`, so in the same step:

- change `python3 -m yawn.worker` in the job script to `python3 -m yawn_slurm.worker`, and anything else at your site
  that runs `-m yawn.` or imports `yawn`;
- cancel the shared jobs still waiting (`squeue -u llm -t PENDING`, then `scancel`; the next request starts a new one;
  a gateway restarted after the upgrade also starts a new one when such a job fails);
- tell users whose own jobs still wait (`squeue -t PENDING -o "%i %u %j" | grep yawn-own-`) to stop them
  (`llm-up NAME --stop`) and start them again.

Jobs already running are not affected: their worker has its code loaded, and registers with the restarted gateway as
before. A job still waiting runs the script as it was when it was submitted (Slurm keeps that copy, not the file), so
once it starts it ends at once with `No module named 'yawn'`. An own job that fails this way ends unused, and its
user's requests go to the shared job until they start it again.

## From a version without `--max-num-seqs` in the job script

Add `--max-num-seqs` and `--scheduling-policy priority` to the job script
([Configuration](configuration.md#the-job-script)), and cancel the shared jobs before restarting the gateway
(`scancel -n yawn-NAME`, and `yawn-NAME+2` ... for each model): a job started before does not say how many requests
its server runs, and is not used.

## From a version whose `llm-up` gave a user's own jobs no `--comment`

Own jobs running or still waiting from that version (`squeue -n yawn-own-NAME -o "%i %u %T %k"` shows them with no
comment) are not taken once they run, as their token would serve all of their user's jobs. Their users stop them
(`llm-up NAME --stop`) and start them again, and are told so when they send a request. Until then a running one is
charged to them all the same: tell them. Upgrade the settling role with the gateway: it reads the comments for the
facts.

## From a version whose settling role always wrote its values

It now starts at its observe stage, and writes them only with `--stage write`
([Getting started](getting-started.md#7-the-settling-role-slurm-administrator-once), step 7). Add that to its
schedule in the same step, or the gateway sends no request that does not say how long to the shared models.

## From a version that asked for a QoS of its own (`yawn`)

That version used a QoS `yawn` with `UsageFactor=0`, listed in every QoS's `Preempt`.

1. Put `llm`'s account right below root with `Fairshare=0`:
   `sacctmgr modify account llm set parent=root fairshare=0`.
2. `yawn` still fits as a place, and its `UsageFactor=0` is no longer needed. To use the place the site already has
   instead: let `llm` use it (`sacctmgr modify user llm set qos=PLACE defaultqos=PLACE`, with PLACE the name of that
   QoS, for example `idle`), restart the gateway, and once
   no job of `llm` is left in `yawn`, take `yawn` out of every QoS's `Preempt` (`sacctmgr modify qos where name=normal
   set Preempt-=yawn`, for each) and remove it (`sacctmgr remove qos yawn`).

Settings of the whole cluster that the earlier version asked for (`preempt/qos`, `qos` in `AccountingStorageEnforce`,
`AllowQos`) are no longer needed for it.
