# Configuration

## The config file

The minimal file is [`examples/config.json`](../examples/config.json) (also shown in
[Getting started](getting-started.md#4-the-config)). Its three keys:

- `listen`: an address that users and compute nodes can reach (IPv4 or a host name; IPv6 is not supported yet).
  Compute nodes register over it, so it is a TCP address.
- `key_socket`: where users get their key. Required: a key is given to the user the kernel says is asking. Its
  directory must be writable only by the `llm` account.
- `models`: the model name users will send, and the job script that serves it.

Run the gateway in a directory of the `llm` account. It keeps its keys and its request log there, readable only by
that account. The shared jobs run as that account too: see [SECURITY.md](../SECURITY.md) on where that directory lives.

Write numbers as JSON numbers, not in quotes. The gateway checks the type and range of every setting when it starts
(and with `--check`) and stops at the first one it cannot use, naming it.

### Per model

| key | default | meaning |
|---|---|---|
| `start_timeout_s` | `1800` | a job that runs this long without serving (not ready yet, or no longer answering, with no request sent to it) is cancelled |
| `retry_after_failure_s` | `600` | after a job failed to start, no new one for this long (also sent as `Retry-After`); also after Slurm refused an extra job of the model |

### Top level

| key | default | meaning |
|---|---|---|
| `url` | from `listen` | the address jobs and user tools are told to use, if it differs from `listen` |
| `facts` | none | the facts file the settling role writes; without it, the shared models take no request that does not say how long |
| `place` | the one that fits | the QoS (where Slurm preempts by QoS) or partition (where it preempts by partition priority) the shared jobs go to, where several fit ([Slurm setup](slurm-setup.md#the-place-for-the-shared-jobs)) |
| `shared_time_limit_min` | `60` | a shared job's time limit, in minutes: the most others in its place wait for it if the gateway is broken ([Slurm setup](slurm-setup.md#how-shared-jobs-are-submitted)) |
| `hold_loading_s` | `300` | how long a request is held while the model loads |
| `hold_s` | `20` | how long a request is held while the job waits in the queue, before the `503` |
| `queue_wait_s` | `600` | how long a request waits for a slot behind others |
| `max_waiting_per_user` | `64` | requests one user may have waiting in the gateway, for all models together (held, or for a slot); more get `429` |
| `poll_s` | `5` | how often Slurm is asked about the jobs |
| `beat_ttl_s` | `45` | a worker not heard from for this long is not used; workers report every quarter of it |
| `backend_timeout_s` | `600` | how long the model may take to send the next bytes |
| `client_timeout_s` | `60` | a client that sends nothing for this long is dropped |
| `max_body_mb` | `32` | the largest request body |
| `max_connections` | `512` | connections at a time; more get a short `503`. Of them, an eighth (at most 64, at least 1 from 2 on) is kept for the workers' registrations and heartbeats: clients' requests get a short `503` beyond the rest, so that a gateway full of waiting requests still accepts its jobs' connections. It does not keep connections from someone who holds them open on purpose without sending a request (they are dropped after `client_timeout_s`) |

## The job script

Start from [`examples/model.sbatch`](../examples/model.sbatch); its comments explain each line. The last line starts
the server through `yawn_slurm.worker`, which tells the gateway how many sequences the server runs at once: the last
`--max-num-seqs` on that line (the smaller `--max-num-active-seqs`, if given, times `-dp`).

- The gateway sends a job that many requests and keeps the rest waiting in Slurm's order, unpaid.
- A request that takes several sequences (vLLM runs an answer of `n` above 1, and a prompt or input of a list, as a
  sequence each) is sent as one. Its parts start in the server as places free, in the order of a number the gateway
  gives each request: that is why the line says `--scheduling-policy priority`.
- Without both `--max-num-seqs` and `--scheduling-policy priority`, the worker says so and ends before it starts the
  server, and the gateway starts no shared job of the model until the script changes. `--check` reports this too, or
  notes a value given as a shell variable, which the worker reads as the job starts. `llm-up` does not need them.
- The worker reads them from the command line, not from a `--config` file.
- Keep the number at or below what the GPU's memory holds at the longest request (vLLM's start log: "Maximum
  concurrency"): where it holds fewer, requests that wait in the server pay for that time.
- A change counts from the model's next job.
- `--max-num-queued-reqs` and `--max-num-queued-tokens` turn requests away whatever their place in the gateway's order
  (`--check` notes them).

Who may change the script, and what it runs: [SECURITY.md](../SECURITY.md).
