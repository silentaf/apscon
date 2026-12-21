"""Collect every headline number used by the paper and the deck into results/numbers.json."""
import json, glob, sys, numpy as np
from common import RESULTS

main = sys.argv[1] if len(sys.argv) > 1 else "tiny"
J = lambda n: json.load(open(RESULTS / n))
P = J(f"probe_{main}.json"); E = J("edge_stats.json"); T = J("tokenizer_mitdb.json")
Q = J(f"quant_{main}.json") if (RESULTS / f"quant_{main}.json").exists() else J("quant_tiny.json")


def sup(kind, fr):
    v = [J(f.split("/")[-1])["test_auc"] for f in glob.glob(str(RESULTS / f"sup_{kind}_tiny_f{fr}_s*.json"))]
    return dict(mean=float(np.mean(v)), std=float(np.std(v)), n=len(v)) if v else None


esp = {}
for line in open(RESULTS / f"esp32_{main}.txt" if (RESULTS / f"esp32_{main}.txt").exists() else RESULTS / "esp32_tiny.txt"):
    t = line.split()
    if t and t[0] in ("beat_ms", "cosine_vs_pytorch"):
        esp.update({t[i]: float(t[i + 1]) for i in range(0, len(t) - 1, 2) if t[i].replace("_", "").isalpha()})
N = dict(
    main=main,
    tokenizer=dict(Se=T["Se"], PPV=T["PPV"], beats=T["beats"]),
    ptbxl=dict(linear=P["ptbxl"]["macro_auc"], per_class=P["ptbxl"]["per_class"],
               frac01=float(np.mean(P["ptbxl_frac"]["0.01"])), frac10=float(np.mean(P["ptbxl_frac"]["0.1"])),
               sup_scratch={f: sup("scratch", f) for f in ["1.0", "0.1", "0.01"]},
               sup_ft={f: sup(f"ft_{main}", f) for f in ["1.0", "0.1", "0.01"]}),
    mitbih=dict(macro_f1=P["mitbih"]["linear"]["macro_f1"], Se=P["mitbih"]["linear"]["Se"], PPV=P["mitbih"]["linear"]["PPV"]),
    incart=dict(macro_f1=P["mitbih"]["cross_incart"]["macro_f1"], Se=P["mitbih"]["cross_incart"]["Se"]),
    svdb=dict(macro_f1=P["mitbih"]["cross_svdb"]["macro_f1"], Se=P["mitbih"]["cross_svdb"]["Se"]),
    anomaly=dict(pooled=P["anomaly"]["pooled_auc"], per_record=P["anomaly"]["mean_record_auc"]),
    cinc=P["cinc2017"], edge=E, quant=Q, esp32=esp)
for nm in ["random"] + [f"abl_{a}" for a in ["no_mbm", "no_vic", "patch", "no_leaddrop", "full_half"]] + ["tiny", "tiny_v2", "small", "small_v2"]:
    f = RESULTS / f"probe_{nm}.json"
    if f.exists():
        p = J(f.name); N.setdefault("variants", {})[nm] = dict(ptbxl=p["ptbxl"]["macro_auc"], mit_f1=p["mitbih"]["linear"]["macro_f1"],
            cinc=p["cinc2017"]["F1_NAO"], anomaly=p["anomaly"]["mean_record_auc"], incart=p["mitbih"]["cross_incart"]["macro_f1"],
            frac01=float(np.mean(p["ptbxl_frac"]["0.01"])))
if (RESULTS / f"robust_{main}.json").exists():
    N["robust"] = J(f"robust_{main}.json")
json.dump(N, open(RESULTS / "numbers.json", "w"), indent=1)
print(json.dumps({k: v for k, v in N.items() if k in ("ptbxl", "variants")}, indent=1))
