# How YAWN works

![How the parts fit](design.svg)

## The problem

On a cluster whose GPUs are shared through Slurm, a model that many people want has no good place. Kept running for
everyone, it holds a GPU around the clock while other jobs wait, and nobody can tell who used it. Left to each user,
everyone starts their own copy of the same model, and the copies compete for the same GPUs.

## The aim, and the facts it rests on

> Make spare GPU time a tool for everyone, without taking it from anyone, and without making inference an exception
> to the site's rules.

Five facts about Slurm:

1. Slurm gives a GPU only to a job. A model kept loaded while nobody asks serves nobody's request.
2. Loading a model takes minutes; a request takes seconds.
3. The site's rules (the order jobs start in, what they cost, who preempts whom, the limits) apply to every job. A
   job's cost is not money: its use is added to its owner's fair-share and moves them back in line the next time the
   cluster is full. Paying and waiting one's turn are one mechanism.
4. Once a job runs, Slurm does not let its QoS change. Who preempts whom is decided by the one way the site chose
   (by QoS, or by partition priority), and jobs of one QoS (or of partitions of one tier) never preempt each other.
   Most sites already have a lowest place, one that every other job may preempt.
5. On a full cluster a job waits in the queue, in the order of priority, and adds no use while it waits.

## The design

Each rule is followed by the fact it comes from.

1. **The model is kept loaded in the site's lowest place**, where every other job that may run on those GPUs can
   preempt it, and its time is paid by the gateway's account (right below root, no shares), not by any real user.
   *Fact 1:* what serves nobody's request must not keep anyone's job from starting, and is not paid twice by those who
   use it (fact 3). Slurm does not preempt within the place (fact 4), so for others there the gateway cancels the shared
   job itself, and a shared job's time limit bounds their wait if the gateway is broken.
2. **A request that does not say how long uses spare GPU time**: it is served while no other job needs the GPU. Work
   that must not be stopped, or that should wait for a GPU in its sender's own turn, says how long (`llm-up --time`)
   and becomes the user's own job. *Fact 4:* one job that carries many people's requests, and the time nobody asks,
   cannot hold each sender's place; it sits where every QoS can preempt it, so it promises spare time and no more.
3. **Use is paid at the rate of a job in the sender's lowest QoS**, their job nearest to spare time. While that use
   would count in nobody's priority (no settling role, one that only shows its values, or one that set them back), a
   request that does not say how long is not served. *Fact 3:* free use would take inference out of line, and a lower
   rate would make inference cheaper than other work. The scale is the site's: where the site makes preemptible work
   cheaper, this is cheaper too.
4. **A GPU-second several requests use at once is paid once**, split by the places they hold in the server. An answer
   of `n`, or a prompt or input of a list, is a part, and each part runs in a place of its own. The gateway keeps a
   copy of each job's places by the server's rules: a place that frees goes to the waiting part with the smallest
   number, and a running part keeps its place until it ends. A request whose parts all wait in the server pays nothing
   for that second. *Rule 3 and fact 3:* a request alone pays the whole second, as its sender's own job would; Slurm
   makes a job pay for what it is given (a job of 8 GPUs pays 8), so the places are the parties; every group of them
   that fits in the server costs the same second, and the fair split (their Shapley value) gives each place an even
   share.
5. **When the model's jobs are full, a request waits** for the next free place in the order Slurm would start its
   sender's job, and pays nothing while it waits. *Fact 5.* There are no per-user quotas. While requests wait, the
   gateway asks Slurm for as many more jobs of the model as they need; these run if there is room, as anyone's job
   would.
6. **A job is sent as many requests at once as its server runs** (its job script's `--max-num-seqs`, read by the
   worker). A request that takes several places is sent as one, not held until they are all free: its parts start as
   places free, and what waits in the server starts in the order of a number the gateway gives each request (vLLM's
   priority scheduling). A request goes beyond the server's number only when all three hold, and only one such request
   at a time:
   - by the gateway's copy of the server's places, a part with a larger number waits there;
   - the parts the server would start before it are fewer than the server's number;
   - fewer than twice the server's number of requests are sent to the job.

   *Fact 5:* the rest wait in the gateway, in Slurm's order and unpaid; how a server runs what it is sent is up to
   whoever writes its job script, as for any job, so the gateway holds back nothing the server could start.
7. **No lab or center keeps a model running for its members, not even paying for it.** *Fact 3:* a job's use counts
   for its one owner, so the others it served would be served without paying, which no job in Slurm allows.

## The job a request is compared with

Within spare time, a request is compared with the job its sender would have run for it: a job of theirs in their
lowest QoS (submitted without `--account`), running while the request runs. Their lowest QoS is the one of theirs the
others can preempt first, then the one of lowest priority, then the cheapest. The request gets that job's place in
line and pays what it would have cost (the GPU time used, at Slurm's billing and that QoS's UsageFactor, in their
fair-share), split as in rule 4. It differs where Slurm leaves no choice, each time by a bounded amount. The first
three are what everyone else gives for it:

- A job that needs the shared job's GPU waits for it to stop, up to KillWait (30 s by default) and the node's clean-up
  (its Epilog), as for any job Slurm stops; a request running then gets that long to finish.
- A job of someone else in the shared jobs' own place waits for the gateway to cancel a shared job: up to a poll
  (`poll_s`, 5 s by default) and KillWait more for each shared job, one at a time; while the gateway is broken, up to
  the shared job's time limit (an hour by default); where `PrivateData=jobs` hides their jobs from the gateway, up to
  that limit always ([Slurm setup](slurm-setup.md#how-shared-jobs-are-submitted)).
- The gateway's account is one more user association, ranked below everyone, which narrows the differences between
  users' fair-share terms to n/(n+1) of them with n users; a site can give them back
  ([Slurm setup](slurm-setup.md#what-the-shared-jobs-cost-others)).
- Use counts in the sender's priority from the settling role's next run, not at once (with the optional
  `job_submit.lua`, a new job has it when submitted). It is recorded by the gateway, not in Slurm's accounting
  (`sacct`, `sshare`), and reaches priority through the SiteFactor.

## Where the copy of the server's places is off

Where the gateway cannot see into the server, its copy of the places differs from what the server runs. On one job,
no user's requests together pay more for a second than that second of their own job would (the shares of a second
add up to it), but the split between users can be off:

- A part's end is seen when its request ends, or, in a streamed answer of several parts, when that part's
  `finish_reason` comes. A non-streamed request of several parts keeps all its places in the copy until its last part
  ends, while the server gives each freed place to the next waiting part. In a simulation (not measured: 8 places,
  parts of 1 to 3 s), a user Slurm starts first who sends non-streamed requests of `n` = 8 one after another paid
  about twice the places they used, and another user's single requests beside them paid nothing (0.00 of theirs);
  with 5 s between the requests of 8, 1.6 and 0.8 times.
- Where the server's memory holds fewer sequences than its number (or it runs fewer, as vLLM may for speculative
  decoding), requests that wait there pay as if they ran: with the tests' stand-in server (not measured on vLLM), 4
  places and memory for 2, four requests of 2 s sent 0.2 s apart paid 0.72 and 0.59 (they ran at once) and 1.39 and
  1.52 (they waited 2 s first).
- A beam search runs in the server as rounds of short requests; the copy holds its places throughout, so its sender
  pays for more than the places used, and others beside it may pay for less. An embedding input that the server
  splits into chunks (`--pooler-config` chunked processing) runs as several sequences and counts as one.
- Requests of the same number are taken in the order the gateway sent them, not as they reached the server.
- With data parallelism (`-dp` 2 or more), each rank has its own places and its own order; the copy counts them as
  one pool, so a part it shows running may wait in a rank, and the order between numbers holds only within a rank.
- A server's order is one number per request: the height of the sender's lowest QoS among the users' lowest QoS of
  the partition (how many lie below it in the chain of "can preempt"), then the priority. Where those QoS are not in
  levels (one can preempt a second, and neither can preempt a third), Slurm orders jobs of QoS that cannot preempt
  each other by priority alone, and the server's order can differ: if QoS normal can preempt guest and labb can
  preempt neither, Slurm starts labb's highest-priority job first, the server normal's. The gateway's queue keeps
  Slurm's order, so only parts that wait in the server can start in another; `--check` names such QoS.
- A client that closes its sending side after the request is taken for gone, and its request is cut.

## The parts

**The shared job.** The model server runs as an ordinary Slurm job of the gateway's account, in a place the site
already has, which the gateway finds in Slurm's settings and adds nothing to
([Slurm setup](slurm-setup.md#the-place-for-the-shared-jobs)). Jobs of a higher QoS or partition tier preempt it,
the gateway cancels it for another user's job in the same place, and with the largest nice a user may give it waits
behind everyone. Its time is paid by the gateway's account, which ranks below everyone whatever it uses, so no real
user's rank moves for it.

**The gateway.** An ordinary user's process in front of the shared job. Keys are handed out over a local socket on
which the kernel identifies the caller, so there is no list of users for an administrator to maintain. It submits the
job when a request comes, holds the request while the model loads, and answers `503` with Slurm's reason while the job
waits. The next waiting request is the one whose user Slurm would start first: the order Slurm gives their own job in
their lowest QoS (a QoS that can preempt the other's first, then the priority terms that differ between users: QoS,
association, fair-share with the shared model's use counted, and age). It records each request's share of the busy
time, at the job's billing and the UsageFactor of the user's lowest QoS, decayed with Slurm's half-life. A server on a
Unix socket, behind a small worker in the job, cannot be reached without going through it.

**The user's own job.** `llm-up --time` runs the same model as the user's own job: queued at their priority, kept for
that long, serving only them, charged by Slurm like any of their jobs. Their requests go to it while it runs.

**The settling role.** Slurm adds usage only to a job's owner, but a privileged user may set a job's SiteFactor, a term
of its priority. The settling role (`contrib/slurm-settle`), run on a schedule, computes from `sshare` each user's
fair-share with their service use added (Slurm's Fair Tree, followed step by step) and writes `PriorityWeightFairshare ×
(F' − F)` into the SiteFactor of their waiting jobs. Their priority is then what the same use in their own jobs would
have given; in one run on a real Slurm (one node, three users), the priorities after a run equal those after the same
use as real usage. It also writes the facts the gateway needs about everyone, so the gateway needs no privilege. When it
cannot reproduce Fair Tree, it sets back what it wrote; then only the service is lost: users' own jobs still serve them,
and the use already recorded counts once it writes again. Details: [Slurm setup](slurm-setup.md#the-settling-role) and
[contrib/slurm-settle](../contrib/slurm-settle/README.md).

## What it gives up

Where Slurm has no job to map a request onto, YAWN does not invent one, and the amounts are not bounded:

- It does not limit use. A user at their job limits, or with their GPU-hour budget spent, can still send requests: use
  is charged to fair-share only, and sites that allocate GPU-hour budgets cannot deduct it.
- On a full cluster the shared model waits behind every job and may be stopped at any moment. Work that must not wait
  or stop runs as the user's own job with `llm-up --time`, at their own priority.
- Extra jobs of a busy model run on the gateway's account, not within each user's own job limits.
- A lab cannot keep one model running on the lab's account for all its members, even paying for it (rule 7). Each
  member can run their own with `llm-up --time`.
- Use goes to the user's default account; only Fair Tree fair-share is supported (the settling role checks this at
  every run).

Operational limits (requests cut at shutdown, jobs that stop answering, connections): [Operations](operations.md#known-limits).

## What has been tested

The tests (`python3 tests/run_tests.py`) run the gateway end to end against a stand-in Slurm and a stand-in model
server, with no GPU. CI runs them on Python 3.8, 3.10, 3.12 and 3.13. On a real Slurm 26.05.1 (one node, the model
server a stand-in), with the earlier version whose shared jobs ran in a QoS of their own, these were checked: starting on request, waiting in the queue, preemption while requests finish,
`llm-up`, the settling role's SiteFactor giving the same priorities as real usage
([`real_slurm_check`](../contrib/slurm-settle/real_slurm_check/README.md)), and (with Slurm built with Lua) the
optional `job_submit.lua` giving new jobs their value at once. An earlier version was run with vLLM on one real Slurm
cluster: start on request, queue, loading, streaming, gateway restart, and refusing requests that bypass the gateway.
This version was checked on the same one-node real Slurm 26.05.1, with two GPUs that Slurm counts but that do not
exist and the model server a stand-in: an ordinary user may give the largest nice, and the job then has priority 1;
with preemption by QoS (an existing lowest QoS) and by partition priority (a tier-0 partition), --check finds the
place and another user's job takes the shared job's GPUs back within a second; the account right below root with
Fairshare 0 ranks last in sshare and the settling role still reproduces Slurm's fair-share; the gateway cancels a
shared job when another user's job waits for GPUs in the same place; backfill starts a shared job early only
where it does not delay a waiting job's planned start; while the settling role only observes, requests that do not
say how long get 503, and once it writes they are served. This version has not run on real GPUs or in production.
