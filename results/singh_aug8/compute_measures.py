import json, glob, math, statistics as st, sys
rows = {}
for f in glob.glob("runs/singh_bursty*/gpt_2l_64d/*/seed_*/*/validation.jsonl"):
    d = f.rsplit("/", 1)[0]
    cfg = json.load(open(d + "/config.json"))
    exp = f.split("/")[1]; opt = cfg["optimizer"]["name"]; lr = cfg["optimizer"]["lr"]
    seed = int(f.split("/")[4].split("_")[1])
    recs = [json.loads(l) for l in open(f)]
    recs.sort(key=lambda r: r["step"])
    if recs[-1]["step"] < 625000: continue
    s = [r["step"] for r in recs]
    g = lambda k, a="restricted_accuracy": [r["metrics"][k][a] for r in recs]
    icl, ho, ciwl, flip, iwl = g("icl_singh"), g("icl_heldout"), g("ciwl"), g("flip"), g("iwl", "full_accuracy")
    i = max(range(len(icl)), key=lambda j: icl[j]); pk = icl[i]
    thr = 0.5 + (pk - 0.5) / 2
    hl = next((s[j] - s[i] for j in range(i, len(icl)) if icl[j] < thr), None)
    tk = next((s[j] for j in range(len(s)) if ciwl[j] >= 0.9), None)
    auc = sum((max(icl[j], .5) - .5 + max(icl[j+1], .5) - .5) / 2 * (math.log10(s[j+1]) - math.log10(s[j])) for j in range(len(s) - 1) if s[j] > 0)
    rows.setdefault((exp, opt, lr), {})[seed] = dict(peak=pk, pkstep=s[i], fin=icl[-1], ho=ho[-1], hl=hl, tk=tk, flip=flip[-1], iwl=iwl[-1], auc=auc)
def fmt(vals, f="{:.3f}"):
    v = [x for x in vals if x is not None]
    if not v: return "never"
    c = "" if len(v) == len(vals) else f"({len(vals)-len(v)}cens)"
    return (f.format(st.mean(v)) + f"[{f.format(min(v))}-{f.format(max(v))}]" if len(v) > 1 else f.format(v[0])) + c
print("exp opt lr seeds | peakICL | pkstep | finalICL | heldout | halflife | ciwl90 | flip | iwl | auc")
for k in sorted(rows):
    sd = rows[k]
    seeds = sorted(x for x in sd if x != 100) or [100]
    vs = [sd[x] for x in seeds]
    col = lambda n, f="{:.3f}": fmt([v[n] for v in vs], f)
    print(*k, seeds, "|", col("peak"), "|", col("pkstep", "{:.0f}"), "|", col("fin"), "|", col("ho"), "|", col("hl", "{:.0f}"), "|", col("tk", "{:.0f}"), "|", col("flip"), "|", col("iwl"), "|", col("auc"))
