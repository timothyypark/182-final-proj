"""Check that a run's checkpoints are complete and loadable: every file loads,
weights are finite and differ from the step-0 init, optimizer state is present,
and re-evaluating a checkpoint reproduces the accuracy logged during training.

  python verify_ckpt.py runs/sweep/adamw_lr1e-3 [--eval]
"""
import argparse, glob, json, os, sys
import torch

p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("--eval", action="store_true")
a = p.parse_args()
paths = sorted(glob.glob(os.path.join(a.run, "ckpt", "step_*.pt")), key=lambda s: int(s.split("_")[-1][:-3]))
assert paths, "no checkpoints"
init = torch.load(paths[0], map_location="cpu")["model"]
ok = True
for path in paths:
    ck = torch.load(path, map_location="cpu")
    finite = all(torch.isfinite(v).all() for v in ck["model"].values() if v.is_floating_point())
    moved = sum((ck["model"][k].float() - init[k].float()).norm().item() for k in init)
    n_state = sum(len(s) for s in ck["opt_main"]["state"].values()) + sum(len(s) for s in ck["opt_rest"]["state"].values())
    good = finite and (ck["step"] == 0 or (moved > 0 and n_state > 0))
    ok &= good
    print(f"{os.path.basename(path):>16} step={ck['step']:>6} size={os.path.getsize(path)/1e6:.1f}MB "
          f"finite={finite} dist_from_init={moved:.1f} opt_state_entries={n_state} {'OK' if good else 'BAD'}")
if a.eval:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from icl.data import EpisodeSampler
    from icl.model import ICLTransformer
    from train import evaluate
    ck = torch.load(paths[-1], map_location="cuda"); c = ck["args"]
    s = EpisodeSampler("cuda", c["data_root"], c["icl_frac"], c["split_seed"], c["augment"], c["min_labels"])
    m = ICLTransformer(s.n_labels, c["width"], c["layers"], c["heads"]).cuda(); m.load_state_dict(ck["model"])
    got = evaluate(m, s, c["eval_n"], "cuda")
    logged = [json.loads(l) for l in open(os.path.join(a.run, "log.jsonl"))]
    logged = [r for r in logged if r["kind"] == "eval" and r["step"] == ck["step"]][-1]
    for k in ("icl/acc2way", "iwl/acc", "override/acc2way", "bursty/acc"):
        match = abs(got[k] - logged[k]) < 0.01; ok &= match
        print(f"re-eval step {ck['step']} {k}: reloaded={got[k]:.4f} logged={logged[k]:.4f} {'OK' if match else 'MISMATCH'}")
print("ALL OK" if ok else "PROBLEMS FOUND"); sys.exit(0 if ok else 1)
