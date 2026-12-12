# Security

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private reporting instead: on the repository page, open the
**Security** tab and choose **Report a vulnerability**. Say what an attacker needs (an account on the cluster? a
valid key?), what they gain, and how to reproduce it.

## What runs as whom

| what | runs as |
|---|---|
| the gateway, and the shared model jobs | an ordinary user, the gateway's account (`llm` in the docs) |
| a user's own job (`llm-up`) | that user |
| the settling role, observe stage | the gateway's account, or an administrator's where `PrivateData` hides usage or jobs; it writes nothing into Slurm |
| the settling role, write stage | an account that may set a job's SiteFactor: an Operator or Administrator in Slurm, SlurmUser, or root. Getting started makes a user of its own (`yawnsettle`) with `AdminLevel=Operator` and no account (so no association); one the site already has, or root, also works. Any of them can also change other jobs, and the first two the accounting database |

Whoever can act as the gateway's account, and root, can read the requests and answers that pass through the gateway,
every user's key (`keys.json` keeps them in plain text, so that `llm-key` can show a user the same key again) and
each user's recorded use. That account can also run any job in the shared jobs' place, at the cost of its own
fair-share only, which is the lowest anyway (`Fairshare=0`), and any other job can preempt it. Give it no login, and
limit its association ([Getting started](docs/getting-started.md), step 3).

Whatever the model server runs, it runs as the gateway's account: code that comes with a model if the server is let
run it (vLLM's `--trust-remote-code`, which the example job script does not pass), or code that breaks into the
server. On a node that mounts the gateway's working directory, such code can read the users' keys (`keys.json`) and
the secret the tokens come from (`job.secret`), send requests as any user, and register in place of the model's later
jobs. If you can, keep that directory where the compute nodes do not mount it (the settling role reads `usage.json`
there; with `job_submit.lua`, from the slurmctld host), with `#SBATCH --chdir` and `--output` in the job script
pointing at a place on the nodes.

## What is trusted, and what the gateway is designed to ensure

- A request is attributed to the cluster user who obtained the key. Keys are handed out only over a local socket on
  which the kernel identifies the caller.
- A model server started through `yawn_slurm.worker` with `{socket}` cannot be used without going through the gateway
  (the tests try paths in and outside `/v1`). It listens on a Unix socket in a directory only the job's account can
  open, and the worker in front of it passes on only requests that carry the job's secret. (A model server's own API key
  is not enough: vLLM, for example, applies its key only to paths under `/v1` and a few other prefixes.)
- One user cannot read another user's requests through the gateway. Every request to a shared server gets a per-user
  `cache_salt`, so a server that honours it (vLLM does) keeps its prefix cache apart per user.
- One user cannot make a shared server start their request before others that Slurm's order puts first. Every request to
  it gets its place in the server's order (the body's `priority`, from Slurm's order), and the gateway always drops a
  client's own `X-Vllm-Priority` and `X-data-parallel-rank` headers.
- The gateway connects only to machines that registered with it, at the address the registration came from. A shared
  job registers with a token of its own, made from the gateway's secret and a mark given to that job (its
  `--comment`): a token seen on the network serves no other job. The gateway does not check that a registration comes
  from the job's node: the address a node's name resolves to and the one its jobs reach the gateway from can differ
  (one network for management, another for jobs), and a job the check refused could not serve.
- `llm-up` runs a model's job script as the user only if nobody but root (or that user) can change it or the
  directories above it. It does not look at what the script runs: the server's program and its environment (a
  virtualenv, a container image, a module), and the model's files if the server is let run code from them. Keep those
  where the gateway's account cannot write either, or it can make the job run its code as the user.
- A user's own job only ever serves that user, as follows.

### Own-job tokens

`llm-up` gets a new token for each job it submits, over the key socket. The token is made from the gateway's secret,
the user and a mark `llm-up` gives the job as its `--comment`; a new key does not change it. A process can register
as that job only with the token, and only while the job runs. The first time a token registers, the gateway checks
with Slurm that the job is that user's running job named as `llm-up` names it, with the token's mark as its comment,
and records in `own_marks.txt` that the mark is that job's. From then on, also after a restart, the token serves that
job alone and the job that token alone, whatever comment anyone sets later; every later registration, and the
worker's word that the job ends, is checked against that record. The gateway does not check that the process is in
that job: whoever holds the token can take its place while it runs.

What remains: a token bound to no job, held by someone who may set the comment of a later job of the same user (that
user, the coordinators of that job's account, Operators and administrators: `scontrol update`), could be registered
for that job before the job's own worker does. A token is bound to no job when its job never registered (it never
ran, or ended before its server answered), when its job ended before the gateway kept this record, and when
`own_marks.txt` is lost: keep it with `job.secret` ([Operations](docs/operations.md#files-in-the-working-directory)).
A job started by an `llm-up` from before these marks (it has no comment) has a token that would serve all of its
user's jobs: the gateway refuses it, and tells the user to stop the job and start it again.

## Known limits

- The gateway speaks plain HTTP. Keep its TCP address on the cluster's internal network; users who connect from
  elsewhere should use an SSH tunnel, or put a TLS proxy in front.
- Everyone who can log in to the host where the gateway runs and has a Slurm association can get a key. Keys do not
  expire. A user replaces theirs with `llm-key --new` (the old one stops working at once). An administrator takes a
  user's key away by deleting its line from `keys.json` in the gateway's working directory, as the gateway's account
  and keeping the file's mode; the gateway reads the file again at the next request after it changes. A user whose
  Slurm association is removed is refused once the gateway has read the associations again, whatever their key.
- Someone who opens many connections and sends nothing, or sends slowly, can hold the gateway's connections until
  `client_timeout_s` drops them (60 s by default), with or without a key. The part kept for the workers' heartbeats
  guards against many waiting requests, not against that.
- While the gateway is down, another user on the same host could bind its TCP port. The key socket cannot be taken
  over when it lives in a directory only the service account can write to.
- A job's worker gets its token through the job's environment (`sbatch --export=ALL`), which Slurm keeps for the job.
  Where the accounting records batch jobs' environments (`AccountingStoreFlags=job_env`), `sacct --env-vars -j JOB`
  shows it to the job's owner, the coordinators of the job's account and of the accounts above it, Operators,
  Administrators, root and SlurmUser; `--check` notes it. Whoever reads it can register in that job's place while it
  runs and receive what is sent to it: for a user's own job, that user's requests; for a shared job, every user's
  requests for that model, which they could also answer. An own job's token serves no other job once its job
  registered. `llm-up` leaves `OPENAI_API_KEY` out of the job's environment (the job needs no key).

## The settling role (contrib/slurm-settle)

- It runs code from its source tree (and imports the gateway's package from it) with the venv's Python: keep both,
  and the Python the venv was made from, where only root can write, not where the gateway's account can.
- At the write stage, its state file (which says which values are the role's own) and its facts must not be writable
  by the gateway's account.
- It moves a waiting job's priority only by the fair-share term the shared model's use would have had, and only on
  jobs whose SiteFactor is 0 or a value it wrote itself. When it cannot reproduce Slurm's fair-share, or the use booked
  exceeds what the gateway's own jobs could have used, it sets what it wrote back to 0
  ([all conditions](contrib/slurm-settle/README.md#what-it-writes-and-when-it-does-not)). Within that cap, whoever can
  write the usage file (the gateway's account) can book use to anyone, up to the time its jobs ran, and move use from
  one user to another.
- The usage file and the facts file are readable by the group the gateway and the settling role share. The usage file
  holds each user's decayed use of the shared model. The facts file holds, for every user, whether and how their job
  could run in each partition the shared jobs may run in (lowest QoS, the QoS and association terms of the priority),
  the fair-share term, and users' own model jobs: things Slurm's `PrivateData` may hide from the gateway's account,
  which now reads them from the file. Slurm's settings are not changed, but if you rely on `PrivateData` for these,
  treat the gateway's account and that group as able to see them. The gateway needs them for everyone, since anyone on
  its host may ask for a key.
