# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""llm-key: print your API key for the LLM gateway. Run it on the host where the gateway runs.

  llm-key          your key (made the first time you ask)
  llm-key --new    replace it with a new one (the old one stops working at once)
  llm-key --usage  your use of the shared models as the gateway recorded it, and when it last counted in Slurm
"""
import json
import sys
import time

from yawn_slurm import common


def usage(d):
    """What `llm-key --usage` prints, from the gateway's answer."""
    days = d.get("halflife_days")
    decay = (f"decayed with Slurm's half-life of {days:g} days" if days else "not decayed, as Slurm's half-life is 0" if days == 0
             else "not decayed yet, as the gateway could not read Slurm's half-life yet")
    lines = [f"{d['user']}: recorded use of the shared models {d['usage']:.1f} (GPU-seconds at the shared jobs' billing and the"
             f" UsageFactor of your lowest QoS, {decay}: the unit of RawUsage in sshare, where it does not appear)"]
    s = d.get("settled") or {}
    at = s.get("t") and time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(s["t"]))
    if not d.get("settling"):
        lines.append("this use does not count in Slurm's priority here: no settling role is set up")
    elif not at:
        lines.append("not counted in Slurm's priority yet: the settling role has not run")
    elif s.get("stage") != "write":
        lines.append(f"the settling role last ran at {at} at its observe stage: it shows the values it would write and writes none,"
                     " so this use does not count in Slurm's priority yet")
    elif s.get("waiting"):
        lines.append(f"the settling role last ran at {at} and waits for Slurm's next priority cycle; what it counted before stays")
    elif s.get("reset"):
        lines.append(f"the settling role could not settle at {at} ({s.get('why')}): your use does not count in Slurm's priority"
                     " until it settles again")
    else:
        lines.append(f"last counted in Slurm's priority at {at}" + (f" (with an error: {s['why']})" if s.get("why") else ""))
    closed = d.get("closed")
    lines.append(f"the shared models take no request that does not say how long now: {closed}; your own job from llm-up still"
                 " serves you" if closed else "the shared models are open")
    lines.append('what it adds to your waiting jobs\' priority (SITE): sprio -u $USER -o "%.15i %.10Y %.10F %.10S"')
    return "\n".join(lines)


def main():
    if "--usage" in sys.argv:
        return print(usage(json.loads(common.ask("usage"))))
    print(common.ask("new" if "--new" in sys.argv else "get"))


if __name__ == "__main__":
    main()
