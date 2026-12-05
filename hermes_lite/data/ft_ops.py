"""Shipping and operating a fine-tune on company data (lesson 61).

    gate            decide whether a fine-tuned model may replace the baseline: it must beat the base model with the
                    best prompt overall, with a paired bootstrap, and no slice (general skills, safety, each intent)
                    may regress by more than a tolerance
    lora_bytes      memory for one LoRA adapter on a given architecture, the arithmetic behind multi-LoRA serving
    erasure_plan    given dataset versions, the adapters trained on them, and an erasure request, list what must be
                    rebuilt and retrained (lineage makes this a lookup instead of an investigation)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hermes_lite.evals.stats import paired_bootstrap


@dataclass
class GateResult:
    ship: bool
    overall: dict[str, Any]
    slices: dict[str, dict[str, Any]]
    reasons: list[str] = field(default_factory=list)


def gate(base: Mapping[str, float], tuned: Mapping[str, float], slice_of: Mapping[str, str],
         max_slice_drop: float = 0.02, seed: int = 0) -> GateResult:
    """Ship only if the tuned model is significantly better overall (95% CI of the paired difference above 0) and
    every slice's mean difference is above -max_slice_drop. Averages hide regressions: a model can gain 10 points on
    the task and lose 8 on safety refusals while the overall number still goes up."""
    overall = paired_bootstrap(dict(base), dict(tuned), seed=seed)
    reasons = []
    if not (overall.get("significant") and overall["mean_diff"] > 0):
        reasons.append(f"overall gain {overall.get('mean_diff', 0):+.3f} is not significant")
    slices: dict[str, dict[str, Any]] = {}
    for s in sorted(set(slice_of.values())):
        ids = [i for i in base if slice_of[i] == s]
        res = paired_bootstrap({i: base[i] for i in ids}, {i: tuned[i] for i in ids}, seed=seed)
        slices[s] = res
        if res["mean_diff"] < -max_slice_drop:
            reasons.append(f"slice {s!r} regressed {res['mean_diff']:+.3f}")
    return GateResult(not reasons, overall, slices, reasons)


@dataclass
class Arch:
    name: str
    layers: int
    hidden: int
    intermediate: int
    kv_dim: int  # n_kv_heads * head_dim (grouped-query attention makes k and v projections narrower)
    params_b: float


LLAMA_3_8B = Arch("Llama-3-8B", layers=32, hidden=4096, intermediate=14336, kv_dim=1024, params_b=8.03)


def lora_params(arch: Arch, r: int, targets: Sequence[str] = ("q", "k", "v", "o", "gate", "up", "down")) -> int:
    """A LoRA adapter on a (d_out x d_in) projection adds r * (d_in + d_out) parameters (lesson 25)."""
    h, i, kv = arch.hidden, arch.intermediate, arch.kv_dim
    shapes = {"q": (h, h), "k": (h, kv), "v": (h, kv), "o": (h, h), "gate": (h, i), "up": (h, i), "down": (i, h)}
    return arch.layers * sum(r * (shapes[t][0] + shapes[t][1]) for t in targets)


def lora_bytes(arch: Arch, r: int, bytes_per_param: int = 2, **kw: Any) -> int:
    return lora_params(arch, r, **kw) * bytes_per_param


@dataclass
class DatasetVersion:
    version: str
    example_ids: set[str]


@dataclass
class Adapter:
    name: str
    trained_on: str  # dataset version


def erasure_plan(lineage: Mapping[str, str], subject_sources: set[str], versions: Sequence[DatasetVersion],
                 adapters: Sequence[Adapter]) -> dict[str, Any]:
    """lineage maps example id -> source record id. Returns the examples to delete, the dataset versions that held
    them, and the adapters trained on those versions, which must be retrained without them (or retired). The base
    model is untouched because the company data only ever went into adapters: one reason to keep it that way."""
    examples = {e for e, src in lineage.items() if src in subject_sources}
    hit_versions = [v.version for v in versions if v.example_ids & examples]
    retrain = [a.name for a in adapters if a.trained_on in hit_versions]
    keep = [a.name for a in adapters if a.trained_on not in hit_versions]
    return {"examples": sorted(examples), "dataset_versions": hit_versions, "retrain": retrain, "unaffected": keep}
