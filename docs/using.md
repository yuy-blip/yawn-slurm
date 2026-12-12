# Using it

For users of a cluster where the gateway runs.

## Key and address

On the host where the gateway runs:

```bash
export OPENAI_API_KEY=$(llm-key)
export OPENAI_BASE_URL=http://192.0.2.10:8080/v1
```

Any OpenAI-compatible client works. From a laptop, forward the port first: `ssh -L 8080:192.0.2.10:8080 LOGIN_NODE`.

Keys are handed out, and requests served, only for users whose own job, sent to the model's partition without
`--account`, could run there: their default account's association in this cluster, let in by the partition with a QoS
it allows, and no limit that forbids jobs. Their use is charged to that association.

## What happens to a request

The first request starts the model's job and waits while the model loads. If the cluster is full, the reply is a `503`
that says why, with a `Retry-After`; the job stays in the queue and starts when Slurm gives it a GPU. Once running, the
job runs until its time limit (60 minutes by default), until another job takes its GPU (the requests running in it get
up to KillWait to finish), or until the gateway cancels it for another job in its place. Its idle time is paid by the
gateway's account, not by any user.

When more requests wait than the job takes at once, the next one goes to the user whose job Slurm would start first.
When several requests run at once, each busy GPU-second is charged once, split by the sequences each request holds in
the server. [Design](design.md) explains both.

## Your own use

`llm-key --usage` prints your recorded use of the shared models: GPU-seconds at the shared jobs' billing and the
UsageFactor of your lowest QoS, decayed with Slurm's half-life. This is the unit of `RawUsage` in `sshare`, where this
use does not appear. It also prints when the settling role last made it count in Slurm's priority. What it adds to your
waiting jobs' priority is the `SITE` column of `sprio -u $USER -o "%.15i %.10Y %.10F %.10S"` (the job, its priority,
its fair-share term, and that). The kernel tells the gateway who asks, so each user sees only their own.

## When the answer is no

The gateway answers in OpenAI's error form, `{"error": {"message", "type", "code"}}`, with the code below; a
`Retry-After` (seconds) says when to try again. Other errors come from the model server itself.

| HTTP | `code` | meaning | `Retry-After` | what to do |
|---|---|---|---|---|
| 503 | `model_starting` | the model was not running; its job was submitted just now | its loading time, at most 60 | try again |
| 503 | `model_loading` | the job runs and the model loads (the request was held `hold_loading_s` first) | the time left, at most 60 | try again |
| 503 | `model_queued` | the cluster is full: the job waits behind every other job (the message has Slurm's estimate) | 60 | try again later, or run your own copy: `llm-up MODEL --time HH:MM:SS` |
| 503 | `model_waiting` | Slurm keeps the job waiting for another reason, named in the message (a reservation, a limit), or does not answer | 60 (15) | try again later, or `llm-up` |
| 503 | `model_held` | the job is held by an administrator or its owner | 60 | ask the administrators |
| 503 | `model_restarting` | the job is stopping or starting again, or stopped answering while the request was tried | 30 | try again |
| 503 | `model_failed` | the model's last job ended before it could answer; none is started for a while | the time left, at most 60 | try again later; tell the administrators if it repeats |
| 503 | `model_paused` | the gateway sends nothing to the shared models now (the message says why) | 60 | tell the administrators; `llm-up` still works |
| 503 | `model_unusable` | the model's job script does not let the gateway share its server | 60 | tell the administrators |
| 503 | `queue_timeout` | the request waited `queue_wait_s` for a place behind others | 60 | try again later, or `llm-up` |
| 503 | `own_job_starting`, `own_job_not_answering` | your own job of the model (`llm-up`) loads, or does not answer; your requests go only there | 10 | try again, or `llm-up MODEL --stop` |
| 503 | `too_many_connections` | the gateway holds as many connections as it takes | 5 | try again |
| 503 | `gateway_error` | the gateway cannot read its keys, or ask Slurm about you, now | 30 | try again |
| 429 | `too_many_requests` | you have `max_waiting_per_user` requests waiting already | 10 | wait for some to end |
| 504 | `model_timeout` | the model sent nothing for `backend_timeout_s`; the request is not sent again | | try a smaller request |
| 401 | `invalid_api_key` | the key is unknown or missing | | `llm-key` |
| 403 | `no_slurm_account` | you have no association whose job could run in the model's partition | | ask for an account |
| 404 | `model_not_found`, `not_found` | no such model (`GET /v1/models` lists them), or no such path | | |
| 400, 413 | `invalid_request`, `invalid_json`, `request_too_large` | no `Content-Length`, a body that is not a JSON object, or one over `max_body_mb`; or a field the server would read as another value than the gateway counts: `n` must be a number (not `"8"` nor `8.0`), `stream` true or false (not `"false"`), `prompt` and `input` a text, texts, token ids or lists of them (an embedding's `input`, or its `messages`, may also be a conversation or a list of them, not both) | | fix the request |
| 500 | `gateway_error` | an error in the gateway | | tell the administrators |
| (in a stream) | `model_interrupted` | the job was stopped while it answered (preempted or restarted): the stream ends with an error event | | send it again |

## Client settings (OpenAI Python SDK)

The gateway sends nothing while it holds a request: up to `hold_loading_s` (300 s) while the model loads, then up to
`queue_wait_s` (600 s) for a place, and an answer that is not streamed comes when it is done. So give the client a
`timeout` longer than those together with the longest answer, and more tries while the model starts or waits for a
GPU:

```python
import openai

client = openai.OpenAI(max_retries=20, timeout=1800)  # the key and the address from OPENAI_API_KEY and OPENAI_BASE_URL
try:
    r = client.chat.completions.create(model="Qwen/Qwen2.5-7B-Instruct", messages=[{"role": "user", "content": "Hello"}])
except openai.APIStatusError as e:  # still no after the tries: e.code is the code above; e.message ends with why
    print(e.status_code, e.code, e.message)
```

Why these values (as of SDK version 3.63):

- The SDK tries a request again after a `408`, `409`, `429` or any `5xx`, waiting what `Retry-After` says (it honours
  up to 120 s, more than the gateway ever sends), up to `max_retries` times (2 by default), unless the reply says
  `x-should-retry: false`. The gateway says so with `504 model_timeout`, `503 model_unusable` and `503 model_held`,
  which the same request soon after would get too.
- An error event in a stream (`model_interrupted`) raises `openai.APIError` and is not tried again.
- Its `timeout` (600 s by default) is not a bound on a try but on each wait for the next bytes (the read timeout of
  its HTTP library). When it runs out, the SDK sends the request again, which then waits at the back of the gateway's
  queue.

## Work that must not be stopped: `llm-up`

A request that does not say how long uses spare GPU time: when another job needs the GPU, the shared job stops, like
any job in a preemptible QoS. Work that must not be stopped, and bulk work, says how long:

```bash
llm-up Qwen/Qwen2.5-7B-Instruct --time 2:00:00   # for two hours the model is this user's
llm-up Qwen/Qwen2.5-7B-Instruct --stop           # done early: pay only up to here
```

`llm-up` runs the model's job script as your own job, on a GPU of its own: queued at your own priority, kept for that
long like any of your jobs, serving only you, and charged to you for that long, used or not. On a full cluster it
waits in the queue like any job.

- While it runs, your requests go to it (while it loads, they wait for it), and the gateway does not record them:
  Slurm charges the job.
- The gateway learns that it runs from the facts. With a settling role, that happens at the role's next run, so up to
  its interval and the length of one run later (a minute or so, or `PriorityCalcPeriod` if it runs that often), plus
  `poll_s` and a heartbeat. Without one, within `poll_s` and a heartbeat. A model usually takes longer to load; until
  then your requests go to the shared model and are recorded there.
- The job's comment holds the mark its token was made for. Do not change it (`scontrol update ... Comment=`, or a
  `job_submit` plugin that sets comments), or the job is not taken.
- It submits the job with your environment, less `OPENAI_API_KEY`: Slurm keeps a job's environment and may record
  it ([SECURITY.md](../SECURITY.md#known-limits)).
