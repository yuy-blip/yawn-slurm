#!/bin/bash
# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
#
# The job that serves a model. The gateway submits it on the first request; `llm-up` submits the same script as
# a user's own job. Edit the lines marked EDIT, and keep it where only root can write (llm-up runs it as the user).
#SBATCH --partition=gpu            # EDIT
#SBATCH --gres=gpu:1               # EDIT
# No --qos and no --time: the gateway gives a shared job the place it found for it (a QoS, or a partition, that every
# other job on those GPUs can preempt: docs/slurm-setup.md), the largest nice a user may give, and its time
# limit, on sbatch's command line, so the shared job waits behind every other job. llm-up runs this same script as
# the user's own job, in the user's own QoS, for the time the user gives.

# yawn_slurm.worker starts the server on a private Unix socket ({socket}), lets only the gateway through, and tells the
# gateway where this job is. YAWN_MODEL is the model name from the gateway's config.
# EDIT: how the server is started at your site (a module, a virtualenv, a container: kept where only root can write,
# as this script), and the Python that has the `yawn_slurm` package in place of python3 (/opt/yawn/bin/python, if installed
# as in docs/getting-started.md). The server
# must listen on the Unix socket {socket} (vLLM: --uds): on a TCP port, other jobs on the node could use it without
# the gateway. If yawn_slurm.worker itself runs inside a container, pass it SLURM_JOB_ID and every variable the gateway or
# llm-up sets (YAWN_GATEWAY, YAWN_TOKEN, YAWN_MODEL, YAWN_BEAT_S): it stops at once without one of them.
# --shutdown-timeout: when Slurm stops the job, requests already running get this many seconds to finish. Set it
# to at most the cluster's KillWait minus 5 s (any job gets KillWait; after it Slurm kills the job, and the worker waits
# this long and 5 s more). 20 fits KillWait 25 s or more (the default KillWait, 30 s, allows up to 25).
# --max-num-seqs: how many sequences the server runs at once (an answer of n, and a prompt or input of a list, is a
# sequence each). The gateway sends a job no more requests than that, the rest wait in the gateway in Slurm's order;
# a request that takes several is sent as one and its parts start as places free. Keep it at or below what the GPU's
# memory holds at the longest request (vLLM's start log: "Maximum concurrency"). The worker reads it from this line
# (with --max-num-active-seqs and -dp, if given), so a change counts from the next job.
# --scheduling-policy priority: what waits in the server starts in the gateway's order (it numbers each request).
# Without both, a shared job of this script is not used (the worker says so and ends); llm-up does not need them.
exec python3 -m yawn_slurm.worker -- vllm serve "$YAWN_MODEL" --uds {socket} --shutdown-timeout 20 --max-num-seqs 64 --scheduling-policy priority
