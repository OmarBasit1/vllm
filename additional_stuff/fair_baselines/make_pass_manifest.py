"""Manifest for the FineMoE one-token pass: the consolidated dataset's
`finemoe_pass_uids.jsonl` (150 train requests per benchmark) joined with
`requests.jsonl` (prompt, max_tokens), shuffled with seed 0 so a stopped run
still covers every benchmark. Refuses any uid whose split is not `train`.

    python make_pass_manifest.py --dataset <dataset dir> --out <manifest.jsonl>
"""

import argparse
import collections
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dataset)
    reqs = {}
    for line in open(d / "requests.jsonl"):
        r = json.loads(line)
        reqs[r["uid"]] = r
    uids = [json.loads(x)["uid"] for x in open(d / "finemoe_pass_uids.jsonl")]
    if len(set(uids)) != len(uids):
        raise SystemExit("duplicate uids in the pass list")
    bad = [u for u in uids if reqs[u]["split"] != "train"]
    if bad:
        raise SystemExit(f"{len(bad)} pass uids are not split=train, e.g. {bad[:3]}")
    random.Random(0).shuffle(uids)
    rows = [{"uid": u, "workload": reqs[u]["benchmark"], "subset": reqs[u]["subset"],
             "prompt": reqs[u]["prompt"], "max_tokens": reqs[u]["max_tokens"]}
            for u in uids]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "requests ->", a.out, dict(collections.Counter(r["workload"] for r in rows)))


if __name__ == "__main__":
    main()
