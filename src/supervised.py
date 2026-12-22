"""Baselines: same PulseLex architecture trained end-to-end from scratch on PTB-XL labels
(optionally initialised from a pretrained checkpoint = fine-tuning)."""
import argparse, json, numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from common import PROC, RUNS, RESULTS
from model import PulseLex

ap = argparse.ArgumentParser()
ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--init", default=None); ap.add_argument("--size", default="tiny"); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--lead_heads", type=int, default=1); ap.add_argument("--init_ckpt", default=None, help="checkpoint file inside runs/INIT (default ckpt.pt)")
a = ap.parse_args(); dev = "cuda"; torch.manual_seed(a.seed)
P = np.load(PROC / "ptbxl.npz")
X = torch.tensor(P["X"], device=dev); LM = torch.tensor(P["lm"], device=dev); R = torch.tensor(P["rpk"].astype(np.int64), device=dev)
Y = torch.tensor(P["y"], device=dev).float(); f = P["fold"]
tr = np.where(f <= 8)[0]; va = np.where(f == 9)[0]; te = np.where(f == 10)[0]
if a.frac < 1:
    tr = np.random.default_rng(a.seed).choice(tr, max(50, int(a.frac * len(tr))), replace=False)
m = PulseLex(a.size, a.lead_heads).to(dev)
if a.init:
    m.load_state_dict(torch.load(RUNS / a.init / (a.init_ckpt or "ckpt.pt"), weights_only=False)["model"])
head = nn.Linear(128, 5).to(dev)
opt = torch.optim.AdamW(list(m.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=0.01)
bs = 128; steps_per = max(1, len(tr) // bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs * steps_per)


def predict(idx):
    m.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 1024):
            j = torch.tensor(idx[i:i + 1024], device=dev)
            out.append(torch.sigmoid(head(m(X[j].float(), LM[j], R[j])[1]).float()).cpu())
    return torch.cat(out).numpy()


def auc(idx):
    p = predict(idx); y = P["y"][idx]
    return float(np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(5)]))


best, best_te = -1, None
for ep in range(a.epochs):
    m.train(); perm = np.random.permutation(tr)
    for i in range(steps_per):
        j = torch.tensor(perm[i * bs:(i + 1) * bs], device=dev)
        x = X[j].float() * (0.9 + 0.2 * torch.rand(len(j), 1, 1, device=dev))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.binary_cross_entropy_with_logits(head(m(x, LM[j], R[j])[1]).float(), Y[j])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    v = auc(va)
    if v > best:
        best, best_te = v, auc(te)
        best_state = ({k: t.clone() for k, t in m.state_dict().items()}, {k: t.clone() for k, t in head.state_dict().items()})
tag = f"sup_{'ft_' + a.init if a.init else 'scratch'}_{a.size}{'_k%d' % a.lead_heads if a.lead_heads > 1 else ''}_f{a.frac}_s{a.seed}"
res = dict(val_auc=best, test_auc=best_te, n_train=int(len(tr)), frac=a.frac, init=a.init)
json.dump(res, open(RESULTS / f"{tag}.json", "w"), indent=1)
(RUNS / tag).mkdir(exist_ok=True)
torch.save({"model": best_state[0], "head": best_state[1], "size": a.size, "args": vars(a)}, RUNS / tag / "ckpt.pt"); print(tag, res, flush=True)
