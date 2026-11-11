"""Treat only the four explicitly named attention/MLP weight matrices per block."""


def parameter_groups(model):
    eligible = set()
    for i, block in enumerate(model.transformer.blocks):
        for suffix in ("attention.qkv.weight", "attention.out.weight", "mlp.0.weight", "mlp.2.weight"):
            eligible.add(f"transformer.blocks.{i}.{suffix}")
    treatment, control, manifest = [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group = "treatment" if name in eligible else "control"
        if group == "treatment" and parameter.ndim != 2:
            raise ValueError("Treatment weights must be matrices")
        (treatment if group == "treatment" else control).append(parameter)
        manifest.append(dict(name=name, shape=list(parameter.shape), group=group))
    if {r["name"] for r in manifest if r["group"] == "treatment"} != eligible:
        raise ValueError("Missing treatment parameter")
    ids = [id(p) for p in treatment + control]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Parameters must belong to exactly one group")
    return treatment, control, manifest
