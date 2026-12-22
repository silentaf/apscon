"""Copy the validation-best checkpoint of runs/RUN (by val.json score) to runs/DEST/ckpt.pt."""
import json, shutil, sys
from common import RUNS
run, dest = sys.argv[1], sys.argv[2]
v = json.load(open(RUNS / run / "val.json"))
best = max(v, key=lambda k: v[k]["score"])
(RUNS / dest).mkdir(exist_ok=True); shutil.copy(RUNS / run / best, RUNS / dest / "ckpt.pt")
json.dump(dict(source=run, ckpt=best, **v[best]), open(RUNS / dest / "selected.json", "w"), indent=1)
print(dest, "<-", run, best, v[best])
