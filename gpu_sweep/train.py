"""Train one model and track ICL / IWL / context-override accuracy.

The optimizer under study (--opt) is applied only to the Transformer weight
matrices. Everything else (ResNet encoder, label embeddings, LayerNorms,
biases, output head) is always trained with the same Adam configuration, so
runs differ only in how the Transformer matrices are updated.

Runs with the same --seed share the initial weights, and runs with the same
--data_seed see the exact same stream of training batches.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from icl.data import EpisodeSampler
from icl.model import ICLTransformer
from icl.muon import Muon

EARLY_CKPTS = (0, 100, 200, 500, 1000, 2000, 5000)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--opt", choices=["adamw", "sgd", "muon"], required=True)
    p.add_argument("--lr", type=float, required=True, help="peak LR for the Transformer matrices")
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--momentum", type=float, default=None, help="default: sgd 0.9, muon 0.95")
    p.add_argument("--rest_lr", type=float, default=3e-4, help="Adam LR for all other parameters")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--warmup", type=int, default=4000)
    p.add_argument("--schedule", choices=["const", "sqrt"], default="const",
                   help="after linear warmup: constant, or inverse-sqrt decay (Chan et al.)")
    p.add_argument("--clip", type=float, default=0.0, help="global grad-norm clip, 0 = off")
    p.add_argument("--p_bursty", type=float, default=0.5)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--augment", action="store_true", help="8x classes via flips/rotations")
    p.add_argument("--icl_frac", type=float, default=0.25)
    p.add_argument("--min_labels", type=int, default=1600)
    p.add_argument("--seed", type=int, default=0, help="model init seed")
    p.add_argument("--data_seed", type=int, default=0, help="training batch stream seed")
    p.add_argument("--split_seed", type=int, default=0, help="IWL/ICL class split seed")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_n", type=int, default=2048, help="sequences per eval metric")
    p.add_argument("--ckpt_every", type=int, default=2_000)
    p.add_argument("--data_root", default="data")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def lr_factor(step, warmup, schedule):
    if step < warmup:
        return (step + 1) / warmup
    return math.sqrt(warmup / (step + 1)) if schedule == "sqrt" and warmup > 0 else 1.0


def grad_norm(params):
    return torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in params if p.grad is not None))


@torch.no_grad()
def evaluate(model, sampler, n, device, chunk=512):
    """Fixed eval set every time (generator reseeded), so curves are comparable
    across steps and across runs."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(12345)
    acc = {}

    def run(name, fn):
        tot = {}
        for _ in range(n // chunk):
            images, labels, info = fn(chunk, g)
            logits = model(images, labels)
            target = labels[:, -1]
            pred = logits.argmax(-1)
            vals = {"acc": (pred == target).float(),
                    "loss": F.cross_entropy(logits, target, reduction="none")}
            if "pair" in info:  # accuracy restricted to the two labels in context
                two = logits.gather(1, info["pair"])
                pred2 = info["pair"].gather(1, two.argmax(-1, keepdim=True)).squeeze(1)
                vals["acc2way"] = (pred2 == target).float()
            if "memorized" in info:  # fraction answering with the in-weights label
                vals["follows_weights"] = (pred == info["memorized"]).float()
            for k, v in vals.items():
                tot[k] = tot.get(k, 0.0) + v.sum().item()
        for k, v in tot.items():
            acc[f"{name}/{k}"] = v / (n // chunk * chunk)

    run("icl", sampler.eval_icl)
    run("icl01", lambda b, gg: sampler.eval_icl(b, gg, label_mode="01"))
    run("iwl", sampler.eval_iwl)
    run("override", sampler.eval_override)
    run("bursty", lambda b, gg: (*sampler.bursty(b, gg), {}))
    model.train()
    return acc


def save_ckpt(path, model, opt_main, opt_rest, step, g, args):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt_main": opt_main.state_dict(),
                "opt_rest": opt_rest.state_dict(), "step": step,
                "data_gen": g.get_state(), "args": vars(args)}, tmp)
    os.replace(tmp, path)


def main():
    args = get_args()
    os.makedirs(os.path.join(args.out, "ckpt"), exist_ok=True)
    device = args.device
    torch.backends.cudnn.benchmark = True

    sampler = EpisodeSampler(device, args.data_root, args.icl_frac, args.split_seed,
                             args.augment, args.min_labels)
    torch.manual_seed(args.seed)
    model = ICLTransformer(sampler.n_labels, args.width, args.layers, args.heads).to(device)
    model = model.to(memory_format=torch.channels_last)
    matrices, rest = model.param_groups()

    if args.opt == "adamw":
        opt_main = torch.optim.AdamW(matrices, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.wd)
    elif args.opt == "sgd":
        opt_main = torch.optim.SGD(matrices, lr=args.lr, momentum=0.9 if args.momentum is None else args.momentum,
                                   weight_decay=args.wd)
    else:
        opt_main = Muon(matrices, lr=args.lr, momentum=0.95 if args.momentum is None else args.momentum,
                        weight_decay=args.wd)
    opt_rest = torch.optim.Adam(rest, lr=args.rest_lr, betas=(0.9, 0.999))
    base_lrs = [(opt_main, args.lr), (opt_rest, args.rest_lr)]

    g = torch.Generator(device=device).manual_seed(args.data_seed)
    step = 0
    last = os.path.join(args.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"])
        opt_main.load_state_dict(ck["opt_main"])
        opt_rest.load_state_dict(ck["opt_rest"])
        g.set_state(ck["data_gen"].cpu())
        step = ck["step"]
        print(f"resumed from step {step}", flush=True)
    else:
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump({**vars(args), "n_iwl": sampler.n_iwl, "n_icl": sampler.n_icl,
                       "n_labels": sampler.n_labels,
                       "n_params_matrices": sum(p.numel() for p in matrices),
                       "n_params_rest": sum(p.numel() for p in rest)}, f, indent=1)

    log_f = open(os.path.join(args.out, "log.jsonl"), "a")

    def log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    def do_eval(step):
        rec = {"step": step, "kind": "eval", **evaluate(model, sampler, args.eval_n, device)}
        log(rec)
        print(f"[{step}] " + " ".join(f"{k}={v:.3f}" for k, v in rec.items()
                                      if k.endswith("/acc") or k.endswith("acc2way")), flush=True)

    if step == 0:
        do_eval(0)
        save_ckpt(os.path.join(args.out, "ckpt", "step_0.pt"), model, opt_main, opt_rest, 0, g, args)

    model.train()
    win_loss, win_n, t0 = 0.0, 0, time.time()
    while step < args.steps:
        f = lr_factor(step, args.warmup, args.schedule)
        for opt, base in base_lrs:
            for grp in opt.param_groups:
                grp["lr"] = base * f
        images, labels = sampler.train_batch(args.batch, args.p_bursty, g)
        loss = F.cross_entropy(model(images, labels), labels[:, -1])
        if not torch.isfinite(loss):
            log({"step": step, "kind": "diverged"})
            print(f"diverged at step {step}", flush=True)
            return
        opt_main.zero_grad(set_to_none=True)
        opt_rest.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        step += 1
        win_loss += loss.item()
        win_n += 1
        if step % args.log_every == 0:
            log({"step": step, "kind": "train", "loss": win_loss / win_n, "lr": args.lr * f,
                 "grad_norm_matrices": grad_norm(matrices).item(),
                 "grad_norm_rest": grad_norm(rest).item(),
                 "weight_norm_matrices": torch.sqrt(sum((p.detach() ** 2).sum() for p in matrices)).item(),
                 "steps_per_s": win_n / (time.time() - t0)})
            win_loss, win_n, t0 = 0.0, 0, time.time()
        opt_main.step()
        opt_rest.step()

        if step % args.eval_every == 0 or step == args.steps:
            do_eval(step)
            t0 = time.time()
        if step in EARLY_CKPTS or step % args.ckpt_every == 0 or step == args.steps:
            save_ckpt(os.path.join(args.out, "ckpt", f"step_{step}.pt"), model, opt_main, opt_rest, step, g, args)
        if step % 2000 == 0 or step == args.steps:
            save_ckpt(last, model, opt_main, opt_rest, step, g, args)
    log({"step": step, "kind": "done"})
    print("done", flush=True)


if __name__ == "__main__":
    main()
