"""Extract frozen PulseLex embeddings for every downstream dataset."""
import argparse, pickle, numpy as np, torch
from common import PROC, RUNS
from model import PulseLex, MAXB
from tokenizer import match

dev = "cuda"


def load_model(run):
    ck = torch.load(RUNS / run / "ckpt.pt", map_location=dev, weights_only=False)
    m = PulseLex(ck["size"], ck.get("args", {}).get("lead_heads", 1)).to(dev); m.load_state_dict(ck["model"]); m.eval()
    return m


@torch.no_grad()
def embed_windows(m, X, LM, RPK, bs=256):
    """X [N,12,1000] -> rec [N,128], h [N,M,d]."""
    recs, hs = [], []
    for i in range(0, len(X), bs):
        x = torch.as_tensor(X[i:i + bs], device=dev).float()
        lm = torch.as_tensor(LM[i:i + bs], device=dev).bool()
        r = torch.as_tensor(RPK[i:i + bs], device=dev).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, rec, _ = m(x, lm, r)
        recs.append(rec.float().cpu()); hs.append(h.float().cpu())
    return torch.cat(recs).numpy(), torch.cat(hs).numpy()


def holter_windows(rec, leads_keep=None):
    """Cut a long record into 10 s windows (stride 5 s); returns arrays + token bookkeeping."""
    x, leads, rpk = rec["x"].astype(np.float32), rec["leads"], rec["rpk"]
    T = x.shape[1]
    full = np.zeros((12, T), np.float32); lm = np.zeros(12, bool)
    for c, k in enumerate(leads):
        if k >= 0 and (leads_keep is None or k in leads_keep):
            full[k] = x[c]; lm[k] = True
    Xw, Rw, owner = [], [], []
    starts = list(range(0, max(T - 1000, 0) + 1, 500))
    for wi, s in enumerate(starts):
        sel = np.where((rpk >= s + 25) & (rpk < s + 955))[0][:MAXB]
        r = np.full(MAXB, -1, np.int64); r[:len(sel)] = rpk[sel] - s
        Xw.append(full[:, s:s + 1000]); Rw.append(r); owner.append((wi, s, sel))
    return np.stack(Xw), np.repeat(lm[None], len(Xw), 0), np.stack(Rw), owner


def holter_beats(m, recs, leads_keep=None):
    """Contextual beat embeddings for every detected beat, labelled by matching annotations."""
    out = []
    for rec in recs:
        Xw, Lw, Rw, owner = holter_windows(rec, leads_keep)
        _, H = embed_windows(m, Xw, Lw, Rw)
        nb = len(rec["rpk"]); best = np.full(nb, 1e9); emb = np.zeros((nb, H.shape[-1]), np.float32)
        for wi, s, sel in owner:
            for j, b in enumerate(sel):
                dist = abs(rec["rpk"][b] - (s + 500))
                if dist < best[b]:
                    best[b] = dist; emb[b] = H[wi, j]
        _, _, _, assign = match(rec["rpk"], rec["ann"])
        ok = assign >= 0
        out.append(dict(rec=rec["rec"], emb=emb[assign[ok]], label=rec["aami"][ok],
                        t=rec["rpk"][assign[ok]], covered=ok.mean()))
    return out


def cinc_embed(m, d):
    """Single-lead (lead I) 10 s windows, stride 5 s, mean-pooled per recording."""
    Xw, Rw, owner = [], [], []
    for i, (x, rpk) in enumerate(zip(d["x"], d["rpk"])):
        x = x.astype(np.float32); T = len(x)
        for s in range(0, max(T - 1000, 0) + 1, 500):
            seg = np.zeros(1000, np.float32); seg[:min(1000, T - s)] = x[s:s + 1000]
            sel = rpk[(rpk >= s + 25) & (rpk < s + 955)][:MAXB] - s
            r = np.full(MAXB, -1, np.int64); r[:len(sel)] = sel
            if len(sel) == 0:
                r[:12] = np.arange(40, 960, 80)
            xx = np.zeros((12, 1000), np.float32); xx[0] = seg
            Xw.append(xx); Rw.append(r); owner.append(i)
    Xw, Rw, owner = np.stack(Xw), np.stack(Rw), np.array(owner)
    LM = np.zeros((len(Xw), 12), bool); LM[:, 0] = True
    rec, _ = embed_windows(m, Xw, LM, Rw)
    E = np.zeros((len(d["x"]), rec.shape[1]), np.float32)
    np.add.at(E, owner, rec); E /= np.bincount(owner)[:, None]
    return E


def main(run, random_init=False, lead_heads=1):
    if random_init:
        torch.manual_seed(0)
    m = load_model(run) if not random_init else PulseLex("tiny", lead_heads).to(dev).eval()
    tag = run if not random_init else ("random" if lead_heads == 1 else f"random_k{lead_heads}")
    res = {}
    P = np.load(PROC / "ptbxl.npz")
    res["ptbxl"], _ = embed_windows(m, P["X"], P["lm"], P["rpk"])
    for nm in ["mitdb", "svdb", "incart"]:
        res[nm] = holter_beats(m, pickle.load(open(PROC / f"{nm}.pkl", "rb")))
    res["cinc2017"] = cinc_embed(m, pickle.load(open(PROC / "cinc2017.pkl", "rb")))
    pickle.dump(res, open(RUNS / f"emb_{tag}.pkl", "wb"))
    print("embedded", tag, {k: (v.shape if hasattr(v, "shape") else len(v)) for k, v in res.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--random", action="store_true")
    ap.add_argument("--lead_heads", type=int, default=1)
    a = ap.parse_args(); main(a.run, a.random, a.lead_heads)
