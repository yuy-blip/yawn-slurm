# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""llm-up: serve a model from your own Slurm job (your account, your QoS, your place in the queue) behind the usual endpoint.

Use it for work that must not be stopped when the cluster gets busy: you name how long, and for that long the model
is yours, like any job of yours: it serves only you, and Slurm charges it to you for as long as it runs, used or not.
  llm-up MODEL --time T [--qos QOS]     start (or show) your job for MODEL, for T (Slurm's --time format)
  llm-up MODEL --stop                   cancel it (you pay only up to here)
Nothing else changes: same URL, same key. While your job runs, your requests for MODEL go to it.
"""
import argparse
import os
import subprocess
import sys

from yawn_slurm import common


def main():
    ap = argparse.ArgumentParser(prog="llm-up", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?")
    ap.add_argument("--qos")
    ap.add_argument("--time")
    ap.add_argument("--stop", action="store_true")
    a = ap.parse_args()
    i = common.info()
    if not a.model:
        sys.exit("name a model: " + ", ".join(i["models"]))
    entry = common.model_entry(i, a.model)
    name = "yawn-own-" + common.slug(a.model)
    jobs = common.my_jobs(name)
    if a.stop:
        for j in jobs:
            subprocess.run(["scancel", j[0]])
            print(f"cancelled job {j[0]}")
        sys.exit(0)
    if jobs:
        print(f"you already have job {jobs[0][0]} ({jobs[0][1]}) for {a.model}")
        sys.exit(0)
    if not a.time:
        sys.exit("say how long with --time (for example --time 2:00:00): for that long the model is yours, and you pay for it")
    script = os.path.realpath(entry["sbatch"])  # it runs as you: root (or you) alone may change it, not the gateway's account
    why = common.changeable(script, {0, os.getuid()})
    if why:
        sys.exit(f"the job script for {a.model} is not run as you, since others may change it: {why}. Tell the administrators"
                 " (it belongs where only root can write)")
    env = {"YAWN_GATEWAY": i["url"], "YAWN_TOKEN": i["job_token"], "YAWN_MODEL": a.model, "YAWN_BEAT_S": str(i["beat_s"])}
    jid = common.submit(name, script, env, a.qos, a.time, mark=i["job_mark"])  # (its token serves this job alone)
    print(f"submitted job {jid} for {a.model} as your own job, for {a.time}.")
    print(f"Slurm charges it to you like any job, used or not. Stop it early: llm-up {a.model} --stop")


if __name__ == "__main__":
    main()
