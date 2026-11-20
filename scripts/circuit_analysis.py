"""Mechanistic analysis of the LR-grid checkpoints: where does each strategy live, and when does it form?

The model is attention-only, so the query token's final residual stream is an exact sum of four parts:

    x_query = feature_proj(query image) + pos_4  (direct path: cannot see the context, so this is where IWL lives)
            + attn_1(query)                        (layer-1 attention output at the query position)
            + attn_2(query)                        (layer-2 attention output at the query position)

For every checkpoint of every run this script records, on the fixed evaluation banks:

  ablations     accuracy with the attention path removed (direct path only), and with the direct path removed
                at the readout (context only), next to the unablated accuracy
  attribution   how much of the decision margin each part contributes, through the final LayerNorm with its
                statistics frozen (direct logit attribution). On flip_val the margin is context label minus
                memorized label, so the sign says which path is winning the conflict.
  attention     layer-2 attention from the query to the matching context label / image, and per-head entropy;
                layer-1 attention from each label token to its own image
  gradients     loss and per-group gradient norms on a fixed batch of training-style sequences, overall and on
                the bursty half only (the half that carries any in-context signal)
  norms         L2 norm of every parameter tensor

Usage:
    python scripts/circuit_analysis.py hf_weights --out results/drawer50/circuit [--runs attn0.001_ctrl0.0003/seed0 ...]

Writes <out>/<attn..._ctrl...>/<seed>/circuit.jsonl, one line per checkpoint. Runs whose folder has fewer than 40
checkpoints are skipped unless --allow-partial is set, so the script can be rerun as downloads complete.
"""

import argparse
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from icl_dynamics.data.omniglot import Dataset
from icl_dynamics.data.singh_eval_banks import load_singh_bank, singh_bank_path
from icl_dynamics.data.singh_sampler import SinghEvalBank, SinghSampler
from icl_dynamics.models.singh_transformer import SinghClassifier
from icl_dynamics.training.singh_runner import _load_features

BANKS = ("icl_heldout", "icl_known", "flip_val", "iwl_val", "iwl_train", "ciwl_val")
GRAD_BATCH = 4096
GRAD_SEED = 2718


# ----------------------------------------------------------------------------- forward with components ----
def attention_forward(block, x):
    """Same computation as SinghAttention.forward, but also returns the attention weights (B, H, T, T)."""
    att = block.attention
    b, t, d = x.shape
    h, hd = att.heads, att.head_dim
    q = att.q(x).reshape(b, t, h, hd).transpose(1, 2)
    k = att.k(x).reshape(b, t, h, hd).transpose(1, 2)
    v = att.v(x).reshape(b, t, h, hd).transpose(1, 2)
    scores = q @ k.transpose(-1, -2) / math.sqrt(hd)
    mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
    w = scores.masked_fill(mask, float("-inf")).softmax(-1)
    out = att.o((w @ v).transpose(1, 2).reshape(b, t, d))
    # the output at the last position, split by source: itself vs the context positions (exact, o is linear)
    w_last = w[:, :, -1:, :]  # (B, H, 1, T)
    self_part = att.o((w_last[..., -1:] @ v[:, :, -1:, :]).transpose(1, 2).reshape(b, 1, d))[:, 0]
    ctx_part = att.o((w_last[..., :-1] @ v[:, :, :-1, :]).transpose(1, 2).reshape(b, 1, d))[:, 0]
    return out, w, self_part, ctx_part


def decompose(model, feats, ctx_labels):
    """Run the model and return the query-position residual components and the attention weights."""
    ctx_feat = model.feature_proj(feats[:, :2])
    ctx_lab = model.label_embedding(ctx_labels)
    q_feat = model.feature_proj(feats[:, 2:3])
    tokens = torch.cat([ctx_feat[:, 0:1], ctx_lab[:, 0:1], ctx_feat[:, 1:2], ctx_lab[:, 1:2], q_feat], dim=1)
    tr = model.transformer
    t = tokens.shape[1]
    pos = tr.position_embedding(torch.eye(tr.position_embedding.in_features, device=tokens.device)[:t])
    x = tokens + pos.unsqueeze(0)
    parts, weights = {}, []
    for i, block in enumerate(tr.blocks, 1):
        a, w, self_part, ctx_part = attention_forward(block, block.norm(x))
        x = x + a
        parts[f"attn{i}_self"], parts[f"attn{i}_ctx"] = self_part, ctx_part
        weights.append(w)
    parts.update(direct=tokens[:, -1], pos=pos[-1].expand_as(tokens[:, -1]), x=x[:, -1])
    return parts, weights


def readout(model, x):
    return model.head(model.transformer.final_norm(x))


def frozen_ln_attribution(model, parts, pair):
    """Contribution of each residual part to the logit margin pair[:,0] - pair[:,1], with the final LayerNorm's
    mean/std frozen at their full-input values. Contributions sum to the true margin up to float error."""
    ln = model.transformer.final_norm
    x = parts["x"]
    mu, var = x.mean(-1, keepdim=True), x.var(-1, unbiased=False, keepdim=True)
    std = (var + ln.eps).sqrt()
    w_diff = model.head.weight[pair[:, 0]] - model.head.weight[pair[:, 1]]  # (B, d)
    b_diff = model.head.bias[pair[:, 0]] - model.head.bias[pair[:, 1]]
    out = {}
    for name in ("direct", "pos", "attn1_self", "attn1_ctx", "attn2_self", "attn2_ctx"):
        c = parts[name]
        contrib = ln.weight * (c - c.mean(-1, keepdim=True)) / std
        out[name] = (w_diff * contrib).sum(-1)
    out["const"] = (w_diff * ln.bias).sum(-1) + b_diff
    return out


# ----------------------------------------------------------------------------- per-bank analysis ----------
def match_index(records):
    """Which context pair (0 or 1) shows the query's class; -1 if neither."""
    out = []
    for r in records:
        c = r["class_ids"]
        out.append(0 if c[0] == c[2] else 1 if c[1] == c[2] else -1)
    return torch.tensor(out)


@torch.inference_mode()
def analyse_bank(model, bank, match, name, batch=1000):
    n = len(bank.targets)
    acc = {k: 0.0 for k in ("full", "ctx_mean_ablated", "self_mean_ablated", "direct_only", "context_only")}
    acc_mem = {k: 0.0 for k in acc}
    attr_sum = {}
    att = {}
    for s in range(0, n, batch):
        f, cl, tg = bank.features[s:s + batch], bank.context_labels[s:s + batch], bank.targets[s:s + batch]
        m = match[s:s + batch].to(f.device)
        parts, weights = decompose(model, f, cl)
        ctx = parts["attn1_ctx"] + parts["attn2_ctx"]      # everything the query read from the context
        slf = parts["attn1_self"] + parts["attn2_self"]    # attention from the query to itself
        variants = {
            "full": parts["x"],
            # mean-ablation keeps magnitudes in distribution: the part is replaced by its batch mean
            "ctx_mean_ablated": parts["x"] - ctx + ctx.mean(0, keepdim=True),     # context reading removed
            "self_mean_ablated": parts["x"] - slf + slf.mean(0, keepdim=True),    # self-attention removed
            "direct_only": parts["direct"] + parts["pos"],                         # image -> head, nothing else
            "context_only": parts["pos"] + ctx,                                    # what was read from context
        }
        cands = bank.candidate_labels[s:s + batch] if bank.candidate_labels is not None else None
        mem = bank.memorized_targets[s:s + batch] if bank.memorized_targets is not None else None
        for k, x in variants.items():
            logits = readout(model, x)
            if cands is not None:  # restricted to the two context labels, as in the team's scoring
                pred = cands.gather(1, logits.gather(1, cands).argmax(-1, keepdim=True)).squeeze(1)
            else:
                pred = logits.argmax(-1)
            acc[k] += (pred == tg).float().sum().item()
            if mem is not None:
                acc_mem[k] += (logits.argmax(-1) == mem).float().sum().item()
        # margin attribution: target vs the other candidate (2-way banks) or vs the memorized label (flip),
        # or vs the best wrong label (IWL banks)
        if mem is not None and name == "flip_val":
            pair = torch.stack([tg, mem], 1)
        elif cands is not None:
            other = torch.where(cands[:, 0] == tg, cands[:, 1], cands[:, 0])
            pair = torch.stack([tg, other], 1)
        else:
            logits = readout(model, parts["x"]).clone()
            logits.scatter_(1, tg[:, None], float("-inf"))
            pair = torch.stack([tg, logits.argmax(-1)], 1)
        for k, v in frozen_ln_attribution(model, parts, pair).items():
            attr_sum[k] = attr_sum.get(k, 0.0) + v.sum().item()
        # attention patterns at the query position (index 4) in layer 2 and layer 1, and label->own image in layer 1
        w2 = weights[1][:, :, 4]  # (B, H, 5)
        w1 = weights[0][:, :, 4]
        ent = -(w2.clamp_min(1e-12).log() * w2).sum(-1).mean().item()
        att["attn2_entropy"] = att.get("attn2_entropy", 0.0) + ent * len(tg)
        att["attn2_self"] = att.get("attn2_self", 0.0) + w2[:, :, 4].mean().item() * len(tg)
        has = m >= 0
        if has.any():
            img_pos = torch.where(m == 0, 0, 2)[has]
            lab_pos = img_pos + 1
            idx = torch.arange(len(tg), device=f.device)[has]
            for layer, w in (("attn2", w2), ("attn1", w1)):
                wm = w[idx]  # (Bm, H, 5)
                att[f"{layer}_match_label"] = att.get(f"{layer}_match_label", 0.0) + wm[torch.arange(len(idx)), :, lab_pos].mean(-1).sum().item()
                att[f"{layer}_match_image"] = att.get(f"{layer}_match_image", 0.0) + wm[torch.arange(len(idx)), :, img_pos].mean(-1).sum().item()
                att[f"{layer}_other_label"] = att.get(f"{layer}_other_label", 0.0) + wm[torch.arange(len(idx)), :, 3 - lab_pos + 1].mean(-1).sum().item()
                att[f"{layer}_match_label_maxhead"] = att.get(f"{layer}_match_label_maxhead", 0.0) + wm[torch.arange(len(idx)), :, lab_pos].max(-1).values.sum().item()
            att["_n_match"] = att.get("_n_match", 0) + int(has.sum())
        # layer 1: label tokens attending to their own image (positions 1->0 and 3->2)
        l1 = weights[0]
        att["attn1_label_to_own_image"] = att.get("attn1_label_to_own_image", 0.0) + 0.5 * (l1[:, :, 1, 0].mean() + l1[:, :, 3, 2].mean()).item() * len(tg)
    out = {f"acc_{k}": v / n for k, v in acc.items()}
    if bank.memorized_targets is not None:
        out.update({f"mem_{k}": v / n for k, v in acc_mem.items()})
    out.update({f"margin_{k}": v / n for k, v in attr_sum.items()})
    nm = att.pop("_n_match", 0)
    for k, v in att.items():
        out[k] = v / (nm if "match" in k or "other" in k else n)
    return out


# ----------------------------------------------------------------------------- gradient signal ------------
def gradient_signal(model, sampler, groups):
    gen = torch.Generator(device=sampler.device).manual_seed(GRAD_SEED)
    feats, cl, tg = sampler.sample_batch(GRAD_BATCH, 0.5, gen)
    bursty = (cl == tg[:, None]).any(1)
    out = {"frac_bursty": bursty.float().mean().item()}
    for tag, sel in (("all", slice(None)), ("bursty", bursty), ("nonbursty", ~bursty)):
        model.zero_grad(set_to_none=True)
        logits = model(feats[sel], cl[sel])
        loss = F.cross_entropy(logits, tg[sel])
        loss.backward()
        out[f"loss_{tag}"] = loss.item()
        out[f"acc_{tag}"] = (logits.argmax(-1) == tg[sel]).float().mean().item()
        for g, params in groups.items():
            out[f"gradnorm_{g}_{tag}"] = math.sqrt(sum((p.grad ** 2).sum().item() for p in params if p.grad is not None))
    model.zero_grad(set_to_none=True)
    return out


def param_groups(model):
    g = {"attention": [], "feature_proj": [], "label_embedding": [], "head": [], "other_control": []}
    for n, p in model.named_parameters():
        if ".attention." in n:
            g["attention"].append(p)
        elif n.startswith("feature_proj"):
            g["feature_proj"].append(p)
        elif n.startswith("label_embedding"):
            g["label_embedding"].append(p)
        elif n.startswith("head"):
            g["head"].append(p)
        else:
            g["other_control"].append(p)
    g["control"] = g["feature_proj"] + g["label_embedding"] + g["head"] + g["other_control"]
    return g


# ----------------------------------------------------------------------------- main -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights_root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", help="run folders relative to weights_root, e.g. attn0.001_ctrl0.0003/seed0")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--max-ckpts", type=int, default=None, help="for quick tests")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.weights_root)

    runs = args.runs or sorted(str(p.relative_to(root)) for p in root.glob("attn*/seed*") if p.is_dir())
    cfg0 = json.load(open(root / runs[0] / "config.json"))
    data = Dataset(cfg0["dataset"])
    feats, _ = _load_features(cfg0, device)
    bank, _ = load_singh_bank(singh_bank_path(data, "drawer", cfg0["seeds"]["evaluation"], cfg0["evaluation"]["episodes"]), data)
    banks = {m: SinghEvalBank(bank["banks"][m], feats, data.T, device) for m in BANKS}
    matches = {m: match_index(bank["banks"][m]) for m in BANKS}
    train_ex = data.drawer_exemplars["train"] if data.drawer_exemplars else None
    sampler = SinghSampler(feats, data.classes["train"], data.labels, data.T, device, train_ex)

    for run in runs:
        rdir = root / run
        cfg = json.load(open(rdir / "config.json"))
        ckpts = sorted((int(re.search(r"step_(\d+)", p.name).group(1)), p) for p in rdir.glob("step_*.safetensors"))
        if len(ckpts) < 40 and not args.allow_partial:
            print(f"skip {run}: {len(ckpts)} checkpoints", flush=True)
            continue
        if args.max_ckpts:
            ckpts = ckpts[:: max(1, len(ckpts) // args.max_ckpts)]
        out_path = Path(args.out) / run / "circuit.jsonl"
        if out_path.exists() and not args.force:
            print(f"done already {run}", flush=True)
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model = SinghClassifier(cfg["model"], data.n_labels).to(device)
        groups = param_groups(model)
        lines = []
        for step, path in ckpts:
            model.load_state_dict(load_file(str(path)))
            model.eval()
            rec = {"step": step, "attn_lr": cfg["optimizer"]["lr"], "control_lr": cfg["optimizer"]["control"]["lr"],
                   "seed": cfg["seeds"]["initialization"], "banks": {}, "param_norms": {}}
            for m in BANKS:
                rec["banks"][m] = analyse_bank(model, banks[m], matches[m], m)
            rec["gradients"] = gradient_signal(model, sampler, groups)
            rec["param_norms"] = {n: p.detach().norm().item() for n, p in model.named_parameters()}
            rec["group_norms"] = {g: math.sqrt(sum(p.detach().norm().item() ** 2 for p in ps)) for g, ps in groups.items()}
            lines.append(json.dumps(rec, sort_keys=True))
        out_path.write_text("\n".join(lines) + "\n")
        print(f"{run}: {len(lines)} checkpoints -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
