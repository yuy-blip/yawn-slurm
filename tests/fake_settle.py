# SPDX-FileCopyrightText: 2026 The YAWN authors
# SPDX-License-Identifier: Apache-2.0
"""A stand-in for the settling role at its write stage, for the tests: every PERIOD seconds, the facts the gateway reads,
read from the stand-in Slurm as a real run reads them, marked as a write stage that settled (the SiteFactor itself is
the real settling role's, tested on its own). The file `fake_settle.stage` beside FACTS_JSON, if there, holds the stage to
write instead (observe), and `fake_settle.stop` stops the writes (the facts then stay as they are).

  python3 fake_settle.py FACTS_JSON GATEWAY_USER [PERIOD]
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from yawn_slurm import facts as factsmod  # noqa: E402


def main():
    path, gateway = sys.argv[1], sys.argv[2]
    period = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    here = os.path.dirname(os.path.abspath(path))
    while True:
        if not os.path.exists(os.path.join(here, "fake_settle.stop")):
            try:
                conf = {k.strip(): v.strip() for k, sep, v in (ln.partition("=") for ln in factsmod._run(["scontrol", "show", "config"]).splitlines()) if sep}
                facts = factsmod.collect(conf, None, lambda name: name.startswith("yawn-own-"), gateway)
                try:
                    stage = open(os.path.join(here, "fake_settle.stage")).read().strip()
                except OSError:
                    stage = "write"
                facts["settled"] = {"t": time.time(), "why": None, "usage_t": time.time(), "site_own": 0, "stage": stage}
                factsmod.write(path, facts)
            except (OSError, ValueError, LookupError, subprocess.SubprocessError):
                pass  # (as a run Slurm does not answer: the facts written before stay)
        time.sleep(period)


if __name__ == "__main__":
    main()
