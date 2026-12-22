"""PulseLex encoder: heartbeats as tokens, any lead subset, beat + record embeddings."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizer import PRE, POST, BEAT_LEN

NL = 12
MAXB = 32

CONFIGS = {
    "tiny":  dict(ch=(16, 32, 48, 64), d=96, layers=2, heads=4, ffn=192, emb=128),
    "small": dict(ch=(32, 64, 96, 128), d=192, layers=4, heads=6, ffn=384, emb=128),
}


def crop_beats(x, rpk):
    """x: [B, L, T], rpk: [B, M] (-1 = pad) -> beats [B, M, L, BEAT_LEN], valid [B, M]."""
    B, L, T = x.shape
    valid = rpk >= 0
    off = torch.arange(-PRE, POST, device=x.device)
    idx = (rpk.clamp(min=0)[:, :, None] + off).clamp(0, T - 1)          # [B, M, W]
    g = x[:, None, :, :].expand(B, idx.shape[1], L, T)
    beats = torch.gather(g, 3, idx[:, :, None, :].expand(B, idx.shape[1], L, BEAT_LEN))
    return beats, valid


def rr_features(rpk, fs=100.0):
    """rpk [B, M] -> [B, M, 4]: prev RR, next RR (s) and both relative to local mean."""
    valid = rpk >= 0
    r = rpk.float()
    prev = torch.zeros_like(r); nxt = torch.zeros_like(r)
    prev[:, 1:] = r[:, 1:] - r[:, :-1]
    nxt[:, :-1] = r[:, 1:] - r[:, :-1]
    vp = torch.zeros_like(valid); vp[:, 1:] = valid[:, 1:] & valid[:, :-1]
    vn = torch.zeros_like(valid); vn[:, :-1] = valid[:, 1:] & valid[:, :-1]
    cnt = vp.sum(1, keepdim=True).clamp(min=1)
    mean = (prev * vp).sum(1, keepdim=True) / cnt
    mean = torch.where(vp.any(1, keepdim=True), mean, torch.full_like(mean, 80.0))
    prev = torch.where(vp, prev, mean); nxt = torch.where(vn, nxt, mean)
    return torch.stack([prev / fs, nxt / fs, prev / mean, nxt / mean], -1) * valid[..., None]


class BeatCNN(nn.Module):
    def __init__(self, ch, d):
        super().__init__()
        c1, c2, c3, c4 = ch
        def blk(i, o, k, s):
            return nn.Sequential(nn.Conv1d(i, o, k, s, k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU())
        self.net = nn.Sequential(blk(1, c1, 7, 1), blk(c1, c2, 5, 2), blk(c2, c3, 5, 2), blk(c3, c4, 3, 2))
        n = BEAT_LEN
        for s in (1, 2, 2, 2):
            n = (n + s - 1) // s
        self.fc = nn.Linear(c4 * n, d)

    def forward(self, b):                     # [N, W] -> [N, d]
        return self.fc(self.net(b[:, None]).flatten(1))


def time_pe(t, d):
    """Continuous sinusoidal encoding of beat time t (seconds) -> [..., d]."""
    i = torch.arange(d // 2, device=t.device, dtype=torch.float32)
    freq = torch.exp(-math.log(100.0) * i / (d // 2)) * 2 * math.pi / 2.0
    a = t[..., None] * freq
    return torch.cat([a.sin(), a.cos()], -1)


class PulseLex(nn.Module):
    def __init__(self, size="tiny", lead_heads=1):
        super().__init__()
        c = CONFIGS[size]; d = c["d"]; self.d = d; self.cfg = c; self.K = lead_heads
        self.beat = BeatCNN(c["ch"], d)
        self.lead_emb = nn.Embedding(NL, d)
        # lead fusion: K attention heads over the available leads (K=1: single weighted average);
        # with K>1 each head learns its own lead weighting, so the token keeps spatial (which-lead) information
        self.lead_att = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, lead_heads))
        if lead_heads > 1:
            self.lead_proj = nn.Linear(lead_heads * d, d)
        self.rr = nn.Linear(4, d)
        self.mask_tok = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, c["heads"], c["ffn"], dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.ctx = nn.TransformerEncoder(layer, c["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.pool_att = nn.Linear(d, 1)
        self.out = nn.Linear(d, c["emb"])
        # masked-beat decoder: predicts the clean waveform of every lead for each token
        self.dec_lead = nn.Embedding(NL, d)
        self.dec = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, BEAT_LEN))

    def tokens(self, x, lead_mask, rpk):
        """Per-beat token vectors before context. x [B,12,T], lead_mask [B,12] bool."""
        beats, valid = crop_beats(x, rpk)                          # [B,M,L,W]
        B, M, L, W = beats.shape
        sel = valid[:, :, None] & lead_mask[:, None, :]           # only encode real beats/leads
        f = torch.zeros(B, M, L, self.d, device=x.device, dtype=self.beat.fc.weight.dtype)
        f[sel] = self.beat(beats[sel]).to(f.dtype)
        f = f + self.lead_emb.weight[None, None]
        if self.K == 1:
            s = self.lead_att(f).squeeze(-1).masked_fill(~lead_mask[:, None, :], -1e4)
            a = torch.softmax(s.float(), -1).to(f.dtype)
            tok = (a[..., None] * f).sum(2)                        # [B,M,d] cross-lead fusion
        else:
            s = self.lead_att(f).masked_fill(~lead_mask[:, None, :, None], -1e4)   # [B,M,L,K]
            a = torch.softmax(s.float(), 2).to(f.dtype)
            tok = torch.einsum("bmlk,bmld->bmkd", a, f).flatten(2)                   # [B,M,K*d]
            tok = self.lead_proj(tok)
        return tok, valid

    def forward(self, x, lead_mask, rpk, mask=None):
        tok, valid = self.tokens(x, lead_mask, rpk)
        if mask is not None:
            tok = torch.where(mask[..., None], self.mask_tok.to(tok.dtype), tok)
        tok = tok + self.rr(rr_features(rpk)) + time_pe(rpk.clamp(min=0).float() / 100.0, self.d)
        h = self.norm(self.ctx(tok, src_key_padding_mask=~valid))   # contextual beat embeddings
        s = self.pool_att(h).squeeze(-1).masked_fill(~valid, -1e4)
        w = torch.softmax(s.float(), -1).to(h.dtype)
        rec = self.out((w[..., None] * h).sum(1))                    # record embedding
        return h, rec, valid

    def decode(self, h):
        """h [B,M,d] -> reconstructed beats [B,M,12,W]."""
        return self.dec(h[:, :, None, :] + self.dec_lead.weight[None, None])


def vicreg(z1, z2, sim=25.0, var=25.0, cov=1.0):
    inv = F.mse_loss(z1, z2)
    def vc(z):
        z = z - z.mean(0)
        std = torch.sqrt(z.var(0) + 1e-4)
        v = F.relu(1 - std).mean()
        c = (z.T @ z) / (z.shape[0] - 1)
        off = c - torch.diag(torch.diag(c))
        return v, off.pow(2).sum() / z.shape[1]
    v1, c1 = vc(z1); v2, c2 = vc(z2)
    return sim * inv + var * (v1 + v2) / 2 + cov * (c1 + c2) / 2


class Projector(nn.Module):
    def __init__(self, i=128, h=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, h))

    def forward(self, z):
        return self.net(z)


if __name__ == "__main__":
    for s in CONFIGS:
        m = PulseLex(s)
        enc = sum(p.numel() for n, p in m.named_parameters() if not n.startswith("dec"))
        print(s, "encoder params", enc)
    x = torch.randn(2, 12, 1000); lm = torch.ones(2, 12, dtype=torch.bool)
    rpk = torch.full((2, MAXB), -1); rpk[:, :12] = torch.arange(50, 1000, 80)[:12]
    h, r, v = PulseLex()(x, lm, rpk)
    print(h.shape, r.shape, v.sum())
