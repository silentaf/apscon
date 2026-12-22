"""Architecture-level edge numbers: params, MACs per beat/window, activation memory, bandwidth."""
import json, torch
from torch.utils.flop_counter import FlopCounterMode
from model import PulseLex, CONFIGS
from common import RESULTS
out = {}
for size, K in [(s, 1) for s in CONFIGS] + [("tiny", 4)]:
    m = PulseLex(size, K).eval(); d = m.d
    enc = sum(p.numel() for n, p in m.named_parameters() if not n.startswith("dec"))
    with FlopCounterMode(display=False) as fc:
        m.beat(torch.randn(1, 70))
    beat_mac = fc.get_total_flops() / 2
    tok = torch.randn(1, 12, d)
    with FlopCounterMode(display=False) as fc:
        h = m.ctx(tok); m.out(h.mean(1))
    ctx_mac = fc.get_total_flops() / 2
    fuse = lambda L: L * (d * d // 2 + (d // 2) * K + K * d) + (K * d * d if K > 1 else 0)   # lead fusion MACs per beat
    key = size if K == 1 else f"{size}_k{K}"
    out[key] = dict(params=enc, fusion_kmac_1lead=round(fuse(1) / 1e3, 1), fusion_kmac_12lead=round(fuse(12) / 1e3, 1), int8_kb=round(enc / 1024, 1), beat_lead_kmac=round(beat_mac / 1e3, 1),
                     context_kmac_M12=round(ctx_mac / 1e3, 1),
                     window_1lead_mmac=round((12 * (beat_mac + fuse(1)) + ctx_mac) / 1e6, 2),
                     window_12lead_mmac=round((144 * beat_mac + 12 * fuse(12) + ctx_mac) / 1e6, 2))
raw12 = 12 * 500 * 10 * 2; raw1 = 1 * 250 * 10 * 2
out["bandwidth"] = dict(raw_12lead_500Hz_10s_bytes=raw12, raw_1lead_250Hz_10s_bytes=raw1, embedding_bytes=128,
                        reduction_12lead=round(raw12 / 128), reduction_1lead=round(raw1 / 128, 1))
json.dump(out, open(RESULTS / "edge_stats.json", "w"), indent=1); print(json.dumps(out, indent=1))
