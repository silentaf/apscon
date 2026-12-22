"""Self-supervised pretraining of PulseLex: masked-beat reconstruction + VICReg view invariance.
All data and augmentation live on the GPU; bf16 autocast."""
import argparse, json, time, math, numpy as np, torch
from scipy import signal
from common import PROC, RUNS, FS
from model import PulseLex, Projector, vicreg, crop_beats, MAXB
from tokenizer import pseudo_beats

p = argparse.ArgumentParser()
p.add_argument("--size", default="tiny"); p.add_argument("--epochs", type=int, default=60)
p.add_argument("--bs", type=int, default=512); p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--name", default=None); p.add_argument("--no_mbm", action="store_true")
p.add_argument("--no_vic", action="store_true"); p.add_argument("--patch", action="store_true")
p.add_argument("--no_leaddrop", action="store_true"); p.add_argument("--same_leads", action="store_true"); p.add_argument("--gain", type=float, default=0.15); p.add_argument("--no_noise", action="store_true")
p.add_argument("--lead_heads", type=int, default=1); p.add_argument("--extra", action="store_true"); p.add_argument("--save_every", type=int, default=0)
p.add_argument("--w_mbm", type=float, default=20.0); p.add_argument("--w_vic", type=float, default=0.04)
p.add_argument("--seed", type=int, default=0); p.add_argument("--resume", action="store_true"); p.add_argument("--limit", type=int, default=0)
a = p.parse_args()
name = a.name or f"{a.size}"
out = RUNS / name; out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda"


def load():
    P = np.load(PROC / "ptbxl.npz"); tr = P["fold"] <= 8
    Xs, Ls, Rs = [P["X"][tr]], [P["lm"][tr]], [P["rpk"][tr]]
    if (PROC / "chapman.npz").exists():
        C = np.load(PROC / "chapman.npz"); Xs.append(C["X"]); Ls.append(C["lm"]); Rs.append(C["rpk"])
    if a.extra:   # PhysioNet Challenge 2021 sources (CPSC 2018, CPSC-Extra, Georgia, PTB); INCART excluded
        C = np.load(PROC / "cinc2021.npz"); Xs.append(C["X"]); Ls.append(C["lm"]); Rs.append(C["rpk"])
    X, L, R = np.concatenate(Xs), np.concatenate(Ls), np.concatenate(Rs).astype(np.int64)
    if a.patch:   # ablation: fixed 0.7 s tokens instead of heartbeats
        pb = pseudo_beats(1000, 70)[:MAXB]; R[:] = -1; R[:, :len(pb)] = pb
    if a.limit:
        X, L, R = X[:a.limit], L[:a.limit], R[:a.limit]
    return (torch.from_numpy(X).to(dev), torch.from_numpy(L).to(dev), torch.from_numpy(R).to(dev))


X, LM, RPK = load()
N = len(X); print("pretraining records:", N, flush=True)
nz = np.load(PROC / "nstdb.npz")
sos = signal.butter(2, 0.5, btype="highpass", fs=FS, output="sos")
NOISE = {k: torch.tensor(signal.sosfiltfilt(sos, nz[k].astype(np.float64), axis=-1).copy(),
                         dtype=torch.float32, device=dev) for k in ["bw", "em", "ma"]}


def noise_segments(kind, B, T=1000):
    n = NOISE[kind]; C, S = n.shape
    st = torch.randint(0, S - T, (B, 12), device=dev); ch = torch.randint(0, C, (B, 12), device=dev)
    idx = st[..., None] + torch.arange(T, device=dev)
    return n[ch[..., None].expand(-1, -1, T), idx]                              # [B,12,T]


def augment(x, lm, rpk, lm_fixed=None):
    B = x.shape[0]
    x = x * (1 - a.gain + 2 * a.gain * torch.rand(B, 1, 1, device=dev)) * (0.95 + 0.1 * torch.rand(B, 12, 1, device=dev))
    if not a.no_noise:
        pw = (x ** 2).mean(-1, keepdim=True).clamp(min=1e-4)
        for k, prob in [("em", 0.4), ("ma", 0.4), ("bw", 0.3)]:
            on = (torch.rand(B, 1, 1, device=dev) < prob).float()
            snr = 3 + 27 * torch.rand(B, 1, 1, device=dev)
            n = noise_segments(k, B); npw = (n ** 2).mean(-1, keepdim=True).clamp(min=1e-6)
            x = x + on * n * torch.sqrt(pw / npw / 10 ** (snr / 10))
        x = x + 0.01 * torch.rand(B, 1, 1, device=dev) * torch.randn_like(x)
    lm2 = lm.clone()
    if not a.no_leaddrop:
        drop = torch.rand(B, device=dev) < 0.6
        k = torch.tensor([1, 1, 2, 3, 6], device=dev)[torch.randint(0, 5, (B,), device=dev)]
        r = torch.rand(B, 12, device=dev).masked_fill(~lm, 2.0)
        rank = r.argsort(1).argsort(1)
        sub = (rank < k[:, None]) & lm
        lm2 = torch.where(drop[:, None], sub, lm)
    if lm_fixed is not None:
        lm2 = lm_fixed
    # random temporal crop (6-10 s) by invalidating tokens outside the window
    st = (torch.rand(B, 1, device=dev) * 400).long(); ln = 600 + (torch.rand(B, 1, device=dev) * 400).long()
    crop = torch.rand(B, 1, device=dev) < 0.5
    inside = (rpk >= st) & (rpk < st + ln)
    rpk2 = torch.where(crop & ~inside, torch.full_like(rpk, -1), rpk)
    none = (rpk2 >= 0).sum(1) == 0
    rpk2[none] = rpk[none]
    return x, lm2, rpk2


model = PulseLex(a.size, a.lead_heads).to(dev); proj = Projector().to(dev)
params = list(model.parameters()) + list(proj.parameters())
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
steps = a.epochs * (N // a.bs); warm = max(1, steps // 20)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
log = []; t0 = time.time(); step = 0; start = 0
if a.resume and (out / "ckpt.pt").exists():
    ck = torch.load(out / "ckpt.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    if "proj" in ck: proj.load_state_dict(ck["proj"])
    if "opt" in ck: opt.load_state_dict(ck["opt"])
    start = ck.get("ep", -1) + 1; log = ck.get("log", [])
    for _ in range(start * (N // a.bs)): sched.step()
    print("resumed at epoch", start, flush=True)
for ep in range(start, a.epochs):
    perm = torch.randperm(N, device=dev); agg = np.zeros(3); nb = 0
    model.train(); proj.train()
    for i in range(0, N - a.bs + 1, a.bs):
        ix = perm[i:i + a.bs]
        x0, lm0, r0 = X[ix].float(), LM[ix], RPK[ix]
        xa, lma, ra = augment(x0, lm0, r0); xb, lmb, rb = augment(x0, lm0, r0, lma if a.same_leads else None)
        va = ra >= 0
        mask = (torch.rand(va.shape, device=dev) < 0.4) & va
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ha, za, _ = model(xa, lma, ra, mask=mask if not a.no_mbm else None)
            _, zb, _ = model(xb, lmb, rb)
            l_mbm = torch.zeros((), device=dev); l_vic = torch.zeros((), device=dev)
            if not a.no_mbm:
                tgt, _ = crop_beats(x0, ra)                                       # clean, all leads
                pred = model.decode(ha).float()
                err = ((pred - tgt) ** 2).mean(-1)                                # [B,M,12]
                w = (mask.float() + 0.25 * (va & ~mask).float())[..., None] * lm0[:, None, :].float()
                l_mbm = (err * w).sum() / w.sum().clamp(min=1)
            if not a.no_vic:
                l_vic = vicreg(proj(za.float()), proj(zb.float()))
            loss = a.w_mbm * l_mbm + a.w_vic * l_vic
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0); opt.step(); sched.step(); step += 1
        agg += [loss.item(), l_mbm.item(), l_vic.item()]; nb += 1
    agg /= max(nb, 1)
    rec = dict(ep=ep, loss=agg[0], mbm=agg[1], vic=agg[2], t=round(time.time() - t0))
    log.append(rec); print(json.dumps(rec), flush=True)
    torch.save({"model": model.state_dict(), "proj": proj.state_dict(), "opt": opt.state_dict(), "ep": ep, "log": log, "size": a.size, "args": vars(a)}, out / "ckpt.pt")
    if a.save_every and (ep + 1) % a.save_every == 0:
        torch.save({"model": model.state_dict(), "ep": ep, "size": a.size, "args": vars(a)}, out / f"ckpt_ep{ep + 1:03d}.pt")
json.dump(log, open(out / "log.json", "w"))
print("done", out, flush=True)
