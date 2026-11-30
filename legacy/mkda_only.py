"""MKDAChi2 for every task and construct of a corpus, without the topic model's fits (James 2026-11-30: "Just do the
mkdachi2 analyses for now"). export_taxonomy.py takes its construct and task ids from the fits' manifests; here they
come from the corpus itself, by the same rule (hid of the label; constructs most contrasts first, so a clash gives the
larger construct the plain id), and mkda_maps writes the same files: RELEASE_DIR/mkda/<constructs|tasks>/<id>_
<uniformity|association>_z.nii.gz, RELEASE_DIR/mkda/summary.json, and the thumbnail shards in OUT_DIR.

usage: python mkda_only.py CORPUS RELEASE_DIR OUT_DIR   (cbmr-gpu venv, PYTHONPATH = task-networks src)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_taxonomy import hid, mkda_maps  # noqa: E402


def ids_and_tasks(H):
    """construct node -> id, task -> {"id"}, and the task nodes, as export_taxonomy.main derives them"""
    P, lab = H["parents"], H["labels"]
    fams = sorted({p for ps in P.values() for p in ps if not p.startswith(("c:", "m:"))})
    tasks = {t: ps for t, ps in P.items() if not t.startswith(("c:", "m:", "x:")) and t != "background" and t not in fams}
    count = {}
    for d in H["docs"].values():
        for a in d["ids"]:
            count[a] = count.get(a, 0) + 1
    nodes = sorted({n for n in list(P) + [p for ps in P.values() for p in ps] if n.startswith("c:")},
                   key=lambda n: (-count.get(n, 0), n))
    used, ids = set(), {}
    for n in nodes:
        h = hid(lab.get(n, n[2:])) or "c"
        while h in used:
            h += "-x"
        used.add(h); ids[n] = h
    T = {t: {"id": "t-" + hid(lab.get(t, t))} for t in tasks}
    return ids, T, tasks


def main():
    corpus, rel, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    rel.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    ids, T, tasks = ids_and_tasks(json.load(open(corpus)))
    print(f"{len(ids)} construct nodes, {len(T)} tasks")
    mkda_maps(corpus, rel, out, ids, T, tasks)


if __name__ == "__main__":
    main()
