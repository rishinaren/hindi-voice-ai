#!/usr/bin/env python
"""JSON helpers for provision.sh, kept in a file rather than inline `python -c`.

Inline Python inside a shell script is a false economy. Two separate bugs in
this project came from it:

  * `python - <<'PY' ... PY <<<"$DATA"` — the here-string silently overrides the
    heredoc, so Python reads the *data* as its source.
  * escaping `"` inside a single-quoted shell string produced literal
    backslashes that Python rejects with "f-string expression part cannot
    include a backslash".

Neither is a Python problem; both are quoting problems that vanish when the code
lives in a file. Reads JSON on stdin, writes a plain line on stdout.

Usage:
  vastai search offers ... --raw | _vast_helpers.py pick-offer
  vastai show user --raw        | _vast_helpers.py balance
  vastai create instance ...    | _vast_helpers.py instance-id
"""
from __future__ import annotations

import json
import sys


def _load():
    try:
        return json.load(sys.stdin)
    except Exception:
        return None


def pick_offer() -> int:
    """Print `<id> <price> <gpu> <cuda> <machine_id>` for the cheapest offer.

    BAD_MACHINE_IDS (comma-separated, from the environment) excludes hosts
    that already FAILED A MEASURED PROBE this session. Without this, the
    cheapest listing keeps getting redrawn no matter how many times its real
    throughput flunks — one host was drawn three times in one afternoon.
    Exclusion is by measured failure only; geography and advertised specs are
    handled elsewhere.
    """
    import os
    offers = _load()
    if not offers or not isinstance(offers, list):
        return 0
    bad = {b for b in os.environ.get("BAD_MACHINE_IDS", "").split(",") if b}
    # `--order dph_total` already sorts, but sort again so this is correct
    # regardless of how the caller invoked the CLI. Picking a non-cheapest
    # offer here costs real money.
    offers = [o for o in offers
              if o.get("dph_total") is not None
              and str(o.get("machine_id", "")) not in bad]
    if not offers:
        return 0
    o = min(offers, key=lambda x: x["dph_total"])
    oid = o.get("id")
    dph = o.get("dph_total", 0.0)
    gpu = str(o.get("gpu_name", "?")).replace(" ", "_")
    cuda = o.get("cuda_max_good", "?")
    machine = o.get("machine_id", "?")
    if oid is None:
        return 0
    print(f"{oid} {dph:.4f} {gpu} {cuda} {machine}")
    return 0


def balance() -> int:
    d = _load()
    if isinstance(d, dict):
        print(f"  balance    : ${d.get('credit', 0):.2f}")
    return 0


def instance_id() -> int:
    d = _load()
    if isinstance(d, dict):
        # Vast returns the contract id under `new_contract`.
        v = d.get("new_contract") or d.get("id") or ""
        if v:
            print(v)
    return 0


def auth_check() -> int:
    """Exit 0 only if this is a real authenticated user payload.

    The vastai CLI exits 0 even on a 403, so the payload is the only reliable
    signal.
    """
    d = _load()
    return 0 if isinstance(d, dict) and "id" in d else 1


COMMANDS = {
    "pick-offer": pick_offer,
    "balance": balance,
    "instance-id": instance_id,
    "auth-check": auth_check,
}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = COMMANDS.get(cmd)
    if fn is None:
        print(f"usage: {sys.argv[0]} [{'|'.join(COMMANDS)}]", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(fn())
