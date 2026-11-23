"""CPU-only paired context/canonical-label probe. No training operations.

Run from repo root. --prepare-only builds/audits real banks without loading weights.
All conditions reuse drawings. Eight balanced episodes per independently sampled pair.
"""

import argparse
import json
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from icl_dynamics.config import digest
from icl_dynamics.data.omniglot import Dataset, atomic_json, file_hash
from icl_dynamics.data.singh_eval_banks import make_singh_bank, load_singh_bank
from icl_dynamics.data.singh_sampler import SinghEvalBank
from icl_dynamics.evaluation.singh_metrics import evaluate_singh
from icl_dynamics.models.singh_transformer import SinghClassifier

BASE = "e6f24d672c93c8f4ffe05ce10460bc7851e55951"
RUN = Path("results/drawer50/runs/drawer_bursty50/gpt_2l_64d/adamw/seed_0/c0cfd811e8963a70")
STEPS = (0, 10011, 625000)


def paired_records(data, pairs=16, seed=20261122):
    if not data.has_drawer_split or data.n_labels != 7712 or data.T != 8:
        raise ValueError("Expected the matched augmented drawer split")
    rng = np.random.default_rng(seed)
    banks = {k: [] for k in ("agree", "swap", "remap")}
    # Distinct base characters across all pilot pairs; fresh split-held-out drawings.
    bases = rng.choice(data._base_arrays["train"], 2 * pairs, replace=False)
    for pair_id in range(pairs):
        a, b = [int(base * data.T + rng.integers(data.T)) for base in bases[2 * pair_id : 2 * pair_id + 2]]
        chars = [a, b]
        canonical = [data.labels[c] for c in chars]
        alternatives = rng.choice(
            np.setdiff1d(np.arange(data.n_labels), canonical), 2, replace=False
        ).tolist()
        support, query = [], []
        for c in chars:
            base = c // data.T
            heldout = data.drawer_exemplars["val"][base]
            assert set(heldout).isdisjoint(data.drawer_exemplars["train"][base])
            s, q = map(int, rng.choice(heldout, 2, replace=False))
            support.append(s)
            query.append(q)
        # Cross support order, query class, and alternative-label assignment.
        for order in ([0, 1], [1, 0]):
            for qi in (0, 1):
                for assignment in (0, 1):
                    labels = {
                        "agree": canonical,
                        "swap": canonical[::-1],
                        "remap": alternatives if assignment == 0 else alternatives[::-1],
                    }
                    for condition, mapping in labels.items():
                        banks[condition].append(
                            dict(
                                pair_id=pair_id,
                                episode_id=len(banks[condition]),
                                assignment=assignment,
                                class_ids=[chars[order[0]], chars[order[1]], chars[qi]],
                                exemplar_ids=[support[order[0]], support[order[1]], query[qi]],
                                context_labels=[mapping[order[0]], mapping[order[1]]],
                                target=mapping[qi],
                                candidate_labels=sorted(mapping),
                                memorized_target=canonical[qi],
                            )
                        )
    return banks


def score_logits(logits, records):
    """Per-example exclusive categories; ties choose the lower vocabulary ID."""
    if logits.shape != (len(records), 7712) or not torch.isfinite(logits).all():
        raise ValueError("Invalid logits")
    rows = []
    for z, r in zip(logits, records):
        ctx, mem = r["target"], r["memorized_target"]
        other = next(c for c in r["candidate_labels"] if c != ctx)
        pred = int(z.argmax())
        if ctx == mem:
            category = "joint" if pred == ctx else "other"
        else:
            category = "context" if pred == ctx else "canonical" if pred == mem else "other"
        candidates = sorted(r["candidate_labels"])
        two_pred = candidates[int(z[candidates].argmax())]
        rows.append(
            dict(
                r,
                prediction=pred,
                category=category,
                two_choice_correct=two_pred == ctx,
                context_logit=float(z[ctx]),
                canonical_logit=float(z[mem]),
                competing_prompt_logit=float(z[other]),
                margin_context_vs_prompt=float(z[ctx] - z[other]),
                margin_context_vs_canonical=float(z[ctx] - z[mem]) if ctx != mem else None,
            )
        )
    return rows


def summarize(rows):
    n = len(rows)
    keys = (
        ("joint", "other")
        if all(r["target"] == r["memorized_target"] for r in rows)
        else ("context", "canonical", "other")
    )
    margins = [r["margin_context_vs_canonical"] for r in rows if r["margin_context_vs_canonical"] is not None]
    return dict(
        examples=n,
        independent_pairs=len({r["pair_id"] for r in rows}),
        full_argmax_rates={k: sum(r["category"] == k for r in rows) / n for k in keys},
        two_choice_accuracy=sum(r["two_choice_correct"] for r in rows) / n,
        mean_margin_context_vs_prompt=float(np.mean([r["margin_context_vs_prompt"] for r in rows])),
        mean_margin_context_vs_canonical=float(np.mean(margins)) if margins else None,
    )


def reference_metrics():
    refs = {}
    for filename in ("checkpoint_evals.jsonl", "validation.jsonl"):
        for line in (RUN / filename).read_text().splitlines():
            row = json.loads(line)
            if row["step"] in STEPS:
                refs[row["step"]] = row["metrics"]
    assert set(refs) == set(STEPS)
    return refs


def verify_pinned_source():
    """Allow the eval commit while requiring the pinned scientific source/reference files."""
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"], check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", BASE, "--", "src", str(RUN)], check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--weights", type=Path, default=Path("hf_weights/attn0.001_ctrl0.0003/seed0"))
    parser.add_argument("--out", type=Path, default=Path("reports/paired_probe"))
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261122)
    args = parser.parse_args()
    if not 1 <= args.pairs <= 256:
        parser.error("Bounded run: 1–256 pairs")
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    args.out.mkdir(parents=True, exist_ok=True)
    config = json.loads((RUN / "config.json").read_text())
    prov = json.loads((RUN / "provenance.json").read_text())
    source_commit = verify_pinned_source()
    data = Dataset(config["dataset"])
    assert data.split_hash == prov["dataset_split_hash"]
    assert sorted(data.labels.values()) == list(range(7712))
    path = make_singh_bank(data, "drawer", config["seeds"]["evaluation"], config["evaluation"]["episodes"])
    baseline, bank_hash = load_singh_bank(path, data)
    assert bank_hash in prov["evaluation_bank_hashes"].values()
    paired = paired_records(data, args.pairs, args.seed)
    atomic_json(args.out / "paired_bank.json", dict(seed=args.seed, split_hash=data.split_hash, banks=paired))
    refs = reference_metrics()
    atomic_json(args.out / "historical_references.json", refs)
    flip = baseline["banks"]["flip_val"]
    leaks = sum(
        any(
            c == r["class_ids"][2] and e == r["exemplar_ids"][2]
            for c, e in zip(r["class_ids"][:2], r["exemplar_ids"][:2])
        )
        for r in flip
    )
    audit = dict(
        base=BASE,
        source_commit=source_commit,
        branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        split_hash=data.split_hash,
        bank_hash=bank_hash,
        paired_bank_hash=digest(paired),
        canonical_mapping_hash=digest(data.labels),
        examples_per_condition=args.pairs * 8,
        existing_flip_identical_support_query=leaks,
        existing_flip_examples=len(flip),
        cpu_threads=4,
        torch=torch.__version__,
        platform=platform.platform(),
        model_evaluation="not run",
        original_feature_hash_available=False,
    )
    atomic_json(args.out / "audit.json", audit)
    if not args.prepare_only:
        # Fail before feature loading or inference unless all actual artifacts exist and match.
        from safetensors.torch import load_file

        artifact = json.loads((args.weights / "artifact_manifest.json").read_text())
        assert artifact["repo"] == "Bnobvey/icl-lr-race-omniglot"
        assert len(artifact["revision"]) == 40
        for filename, expected in artifact["sha256"].items():
            assert file_hash(args.weights / filename) == expected
        assert json.loads((args.weights / "config.json").read_text()) == config
        downloaded_log = [
            json.loads(line) for line in (args.weights / "validation.jsonl").read_text().splitlines()
        ]
        assert downloaded_log == [
            json.loads(line) for line in (RUN / "validation.jsonl").read_text().splitlines()
        ]
        root = Path(config["dataset"]["root"])
        meta = json.loads((root / "features_meta.json").read_text())
        assert meta["weights"] == "ResNet18_Weights.IMAGENET1K_V1"
        assert meta["augmentation"] == {
            "rotations": [0, 1, 2, 3],
            "flip": True,
            "n_transforms": 8,
            "transform_spec": "rot k*90 CCW then optional LR flip; vcid = base*8 + t",
        }
        assert meta["image_polarity"] == (
            "dark strokes on white background (raw Omniglot PNG convention, no inversion)"
        )
        assert meta["preprocessing"] == (
            "Resize(224) bilinear -> grayscale replicated to 3ch -> /255 -> "
            "ImageNet normalize (no center-crop, input is square)"
        )
        assert meta["shape"] == [1623, 8, 20, 512] and meta["dtype"] == "float32"
        assert meta["images_npy_sha256"] == data.manifest["images_sha256"]
        assert file_hash(root / "features.npy") == meta["features_sha256"]
        # mmap avoids a second 530 MB full-cache copy; only banks are materialized.
        features = torch.from_numpy(np.load(root / "features.npy", mmap_mode="c"))
        baseline_banks = {k: SinghEvalBank(v, features, data.T, "cpu") for k, v in baseline["banks"].items()}
        probe_banks = {k: SinghEvalBank(v, features, data.T, "cpu") for k, v in paired.items()}
        model = SinghClassifier(config["model"], data.n_labels).eval().requires_grad_(False)
        parity, output = {}, {}
        # Validate all three checkpoints before the new probe; exact integer counts required.
        with torch.inference_mode():
            for step in STEPS:
                model.load_state_dict(
                    load_file(str(args.weights / f"step_{step:06d}.safetensors")), strict=True
                )
                got = evaluate_singh(model, baseline_banks, 128)
                parity[step] = dict(actual=got, expected=refs[step], exact=got == refs[step])
            atomic_json(args.out / "parity.json", parity)
            if not all(p["exact"] for p in parity.values()):
                raise RuntimeError("Baseline parity failed; inspect parity.json. No probe metrics produced.")
            for step in STEPS:
                model.load_state_dict(
                    load_file(str(args.weights / f"step_{step:06d}.safetensors")), strict=True
                )
                output[step] = {}
                for condition, bank in probe_banks.items():
                    rows = []
                    for s in range(0, len(bank), 128):
                        logits = model(bank.features[s : s + 128], bank.context_labels[s : s + 128])
                        rows.extend(score_logits(logits, bank.records[s : s + 128]))
                    (args.out / f"examples_{step:06d}_{condition}.jsonl").write_text(
                        "".join(json.dumps(r) + "\n" for r in rows)
                    )
                    output[step][condition] = summarize(rows)
        atomic_json(args.out / "metrics.json", output)
        audit.update(model_evaluation="completed", artifact=artifact, feature_metadata=meta)
    audit.update(
        wall_seconds=time.monotonic() - started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    atomic_json(args.out / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
