"""Collect every number used by the paper and the deck into results/numbers.json.

Main model = final recipe (4-head lead fusion, CinC-2021 extra data, validation-selected checkpoint),
3 pretraining seeds; probe metrics are mean (sd) over seeds. Seed 0 is the pre-designated hardware model:
quantization, robustness, vocabulary, C export and ESP32 numbers come from it.
"""
import json, glob, numpy as np
from common import RESULTS, RUNS

J = lambda n: json.load(open(RESULTS / n))
SEEDS = [0, 1, 2]; MAIN = "final_s0"


def probe_row(p):
    m = p["mitbih"]
    return dict(ptbxl=p["ptbxl"]["macro_auc"], frac01=float(np.mean(p["ptbxl_frac"]["0.01"])),
                frac10=float(np.mean(p["ptbxl_frac"]["0.1"])), mit_f1=m["linear"]["macro_f1"],
                mit_SeS=m["linear"]["Se"]["S"], mit_PpvS=m["linear"]["PPV"]["S"], mit_SeV=m["linear"]["Se"]["V"],
                mit_PpvV=m["linear"]["PPV"]["V"], mit_SeN=m["linear"]["Se"]["N"],
                incart=m["cross_incart"]["macro_f1"], incart_SeV=m["cross_incart"]["Se"]["V"],
                svdb=m["cross_svdb"]["macro_f1"], cinc=p["cinc2017"]["F1_NAO"], cinc_A=p["cinc2017"]["F1"]["A"],
                anomaly=p["anomaly"]["mean_record_auc"], ano_pool=p["anomaly"]["pooled_auc"])


def agg(rows):
    return {k: dict(mean=float(np.mean([r[k] for r in rows])), sd=float(np.std([r[k] for r in rows])))
            for k in rows[0]}


def sup(pattern):
    v = [J(f.split("/")[-1])["test_auc"] for f in glob.glob(str(RESULTS / pattern))]
    return dict(mean=float(np.mean(v)), sd=float(np.std(v)), n=len(v)) if v else None


esp = {}
for line in open(RESULTS / f"esp32_{MAIN}.txt"):
    t = line.split()
    if t and t[0] in ("beat_ms", "cosine_vs_pytorch", "cpu_mhz", "min_free_heap"):
        esp.update({t[i]: float(t[i + 1]) for i in range(0, len(t) - 1, 2) if t[i].replace("_", "").isalpha()})
build = open(RESULTS / "esp32_build_final.txt").read().split()
esp["flash_bytes"] = int(build[build.index("Sketch") + 2]); esp["static_ram_bytes"] = int(build[build.index("Global") + 3])

N = dict(
    main=MAIN,
    final=agg([probe_row(J(f"probe_final_s{s}.json")) for s in SEEDS]),
    final_seeds={s: probe_row(J(f"probe_final_s{s}.json")) for s in SEEDS},
    random_k4=probe_row(J("probe_random_k4.json")),
    old_main=probe_row(J("probe_tiny.json")),
    selected={s: json.load(open(RUNS / f"final_s{s}" / "selected.json")) for s in SEEDS},
    sup_scratch={f: sup(f"sup_scratch_tiny_k4_f{f}_s*.json") for f in ["1.0", "0.1", "0.01"]},
    sup_ft={f: sup(f"sup_ft_final_s*_tiny_k4_f{f}_s*.json") for f in ["1.0", "0.1", "0.01"]},
    tokenizer=J("tokenizer_mitdb.json"), edge=J("edge_stats.json"), quant=J(f"quant_{MAIN}.json"),
    robust=J(f"robust_{MAIN}.json"), vocab=J(f"vocab_{MAIN}.json"), esp32=esp,
    ablations={n: probe_row(J(f"probe_{n}.json")) for n in
               ["tiny", "abl_full_half", "abl_no_mbm", "abl_no_vic", "abl_no_leaddrop", "abl_patch", "small"]},
    development={r: max(json.load(open(RUNS / r / "val.json")).values(), key=lambda v: v["score"])
                 for r in ["p1_k1", "p1_k4", "p2_k4_vic0.01", "p2_k4_vic0.15", "p3_k4_extra"]},
)
N["tokenizer"].pop("per_record", None)
json.dump(N, open(RESULTS / "numbers.json", "w"), indent=1)
print(json.dumps({k: N[k] for k in ("final", "sup_scratch", "sup_ft", "esp32")}, indent=1)[:3000])
