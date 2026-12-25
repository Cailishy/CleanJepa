"""Prediction relations, prediction graphs, and visibility/equivalence checks (CleanJepa 2.0).

A `PredictionRelation` describes one predictive task using ordinary tensors: which representation
provides context (`source`), which representation is predicted (`target`), optional token indices,
optional conditioning (`condition`), target grouping, visibility constraint (`"full"`, `"isolated"`,
or `"causal"`), and whether gradients stop at the target. A `PredictionGraph` collects relations
without imposing a custom tensor hierarchy or owning the training loop—PyTorch modules and explicit
loops remain in charge.

`check_visibility` verifies that perturbing forbidden inputs leaves predictions and gradients
unchanged (and catches deliberate leaks in a control). `check_step_equivalence` verifies that an
optimized execution path matches a reference path in outputs, loss, and parameter gradients.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

VALID_VISIBILITIES: tuple[str, ...] = ("full", "isolated", "causal")
VALID_EXECUTION_STRATEGIES: tuple[str, ...] = (
    "shared_prefix",
    "folded_batch",
    "joint",
    "single",
)


def _validate_indices(name: str, tensor: torch.Tensor | None) -> None:
    if tensor is None:
        return
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
        raise TypeError(f"{name} must be an integer tensor, got dtype={tensor.dtype}.")
    if tensor.ndim < 2:
        raise ValueError(f"{name} must have at least 2 dims (B, ...), got shape {tuple(tensor.shape)}.")


@dataclass(frozen=True)
class PredictionRelation:
    """Declarative specification of one context-to-target prediction using ordinary tensors.

    Args:
        name: Unique identifier for this relation within a `PredictionGraph`.
        source: Name of the context/source representation node (e.g. `"context"`, `"view_0"`).
        target: Name of the target representation node (e.g. `"target"`, `"view_1"`).
        source_indices: Optional integer index tensor into `source`, shape `(B, Mc)`.
        target_indices: Optional integer index tensor into `target`, shape `(B, Mt)` or `(B, K, Mb)`.
        condition: Optional conditioning tensor (e.g. actions `(B, T, A)` or horizon).
        group: Optional grouping tag for batching compatible relations or defining statistical axes.
        visibility: Visibility constraint between tokens/targets: `"full"`, `"isolated"`, or `"causal"`.
        stop_gradient_target: Whether gradients stop at the target representation (default True).
        context_reads_target: Whether context/source tokens attend to target tokens. Defaults to
            `True` for `visibility="full"` and `False` for `"isolated"` / `"causal"`. Must be
            `True` for `"full"` and `False` for `"causal"`; `"isolated"` allows both
            (`False` for prefix-isolated shared-prefix execution, `True` for bidirectional
            per-block I-JEPA).
        stat_axes: Optional non-empty tuple of unique tensor axes along which samples share
            statistics (e.g. `(0,)` for per-view/per-step stats, `(0, 1)` for pooled windows).
    """

    name: str
    source: str
    target: str
    source_indices: torch.Tensor | None = None
    target_indices: torch.Tensor | None = None
    condition: torch.Tensor | None = None
    group: str | None = None
    visibility: str = "full"
    stop_gradient_target: bool = True
    context_reads_target: bool | None = None
    stat_axes: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        for field_name in ("name", "source", "target"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string, got {value!r}.")
        if self.visibility not in VALID_VISIBILITIES:
            raise ValueError(
                f"Unknown visibility={self.visibility!r}; expected one of {VALID_VISIBILITIES}."
            )
        if self.context_reads_target is None:
            object.__setattr__(self, "context_reads_target", self.visibility == "full")
        else:
            if not isinstance(self.context_reads_target, bool):
                raise TypeError(
                    "context_reads_target must be a bool or None, "
                    f"got {type(self.context_reads_target).__name__}."
                )
            if self.visibility == "full" and not self.context_reads_target:
                raise ValueError("visibility='full' requires context_reads_target=True.")
            if self.visibility == "causal" and self.context_reads_target:
                raise ValueError("visibility='causal' requires context_reads_target=False.")
        if self.stat_axes is not None:
            if not isinstance(self.stat_axes, tuple):
                raise TypeError(
                    f"stat_axes must be a tuple of ints or None, got {type(self.stat_axes).__name__}."
                )
            if not self.stat_axes:
                raise ValueError("stat_axes must be a non-empty tuple of unique ints.")
            if any(not isinstance(ax, int) or isinstance(ax, bool) for ax in self.stat_axes):
                raise TypeError(f"stat_axes entries must be ints, got {self.stat_axes!r}.")
            if len(set(self.stat_axes)) != len(self.stat_axes):
                raise ValueError(f"stat_axes entries must be unique, got {self.stat_axes!r}.")
        _validate_indices("source_indices", self.source_indices)
        _validate_indices("target_indices", self.target_indices)


def _tensor_shape_key(tensor: torch.Tensor | None) -> tuple[int, ...] | None:
    return None if tensor is None else tuple(tensor.shape)


@dataclass(frozen=True)
class PredictionGraph:
    """Ordered collection of `PredictionRelation`s describing a predictive task.

    The graph describes dependencies and grouping; user PyTorch modules execute it explicitly.
    """

    relations: tuple[PredictionRelation, ...]

    def __post_init__(self) -> None:
        if not self.relations:
            raise ValueError("PredictionGraph requires at least one PredictionRelation.")
        seen: set[str] = set()
        for rel in self.relations:
            if not isinstance(rel, PredictionRelation):
                raise TypeError(f"Expected PredictionRelation, got {type(rel).__name__}.")
            if rel.name in seen:
                raise ValueError(f"Duplicate relation name {rel.name!r} in PredictionGraph.")
            seen.add(rel.name)

    def by_name(self, name: str) -> PredictionRelation:
        """Return the relation with `name`, or raise `KeyError`."""
        for rel in self.relations:
            if rel.name == name:
                return rel
        raise KeyError(f"Unknown relation {name!r}; available: {[r.name for r in self.relations]}.")

    def nodes(self) -> tuple[str, ...]:
        """Ordered unique representation node names referenced as sources or targets."""
        seen: dict[str, None] = {}
        for rel in self.relations:
            seen.setdefault(rel.source, None)
            seen.setdefault(rel.target, None)
        return tuple(seen)

    def batch_groups(self) -> list[tuple[PredictionRelation, ...]]:
        """Group candidate relations that share structure and tensor shapes.

        Relations fall in the same candidate group when they share `(source, target, group,
        visibility, context_reads_target, stop_gradient_target, stat_axes)` and matching shapes
        for `source_indices`, `target_indices`, and `condition`. Order of first appearance is
        preserved. Matching shapes alone do not establish that a prefix can be shared or that
        batching preserves semantics.
        """
        buckets: dict[tuple[Any, ...], list[PredictionRelation]] = {}
        for rel in self.relations:
            key = (
                rel.source,
                rel.target,
                rel.group,
                rel.visibility,
                rel.context_reads_target,
                rel.stop_gradient_target,
                rel.stat_axes,
                _tensor_shape_key(rel.source_indices),
                _tensor_shape_key(rel.target_indices),
                _tensor_shape_key(rel.condition),
            )
            buckets.setdefault(key, []).append(rel)
        return [tuple(items) for items in buckets.values()]


@dataclass(frozen=True)
class ExecutionPlan:
    """Legal execution strategy derived purely from a compatible group of `PredictionRelation`s.

    Attributes:
        relations: Grouped relations sharing structure and shapes.
        strategy: One of `"shared_prefix"`, `"folded_batch"`, `"joint"`, or `"single"`.
        visibility: Visibility constraint shared by `relations`.
        context_reads_target: Whether context tokens attend to target tokens.
        can_share_prefix: True iff prefix states are identical across all `K > 1` branches and
            may be computed once per layer.
        can_skip_final_prefix_mlp: True iff a distinct prefix is discarded after final-layer
            branch attention, making the final prefix MLP dead compute.
        causal_prefix: True iff prefix self-attention is causal.
        causal_branches: True iff branch self-attention is causal.
        stop_gradient_target: Target gradient rule shared by `relations`.
        stat_axes: Optional statistical reduction axes shared by `relations`.
    """

    relations: tuple[PredictionRelation, ...]
    strategy: str
    visibility: str
    context_reads_target: bool
    can_share_prefix: bool
    can_skip_final_prefix_mlp: bool
    causal_prefix: bool
    causal_branches: bool
    stop_gradient_target: bool
    stat_axes: tuple[int, ...] | None

    def __post_init__(self) -> None:
        if self.strategy not in VALID_EXECUTION_STRATEGIES:
            raise ValueError(
                f"Unknown strategy={self.strategy!r}; expected one of {VALID_EXECUTION_STRATEGIES}."
            )
        if self.visibility not in VALID_VISIBILITIES:
            raise ValueError(
                f"Unknown visibility={self.visibility!r}; expected one of {VALID_VISIBILITIES}."
            )


def plan_execution(
    graph_or_relations: PredictionGraph | Sequence[PredictionRelation],
) -> list[ExecutionPlan]:
    """Derive legal execution plans from a `PredictionGraph` or sequence of `PredictionRelation`s.

    Performs pure semantic analysis with zero runtime tensor comparisons:
    - Groups compatible 2D/`None` relations via `PredictionGraph.batch_groups()`. Candidate groups
      with 3D `(B, K, Mb)` `target_indices` are split into one plan per relation using branch
      count `K` (rather than `"single"`).
    - `"shared_prefix"`: `K > 1`, `visibility in ("isolated", "causal")`,
      `not context_reads_target`, and identical `source_indices` object across the plan.
    - `"joint"`: `visibility == "full"` with shared `source_indices` (including singletons and
      split 3D relations). Grouped compatible `"full"` 2D relations attend jointly across targets;
      `"isolated"` relations never attend across targets.
    - `"folded_batch"`: `K > 1` when the prefix cannot be shared (`context_reads_target=True`
      with `"isolated"`, or distinct `source_indices` objects).
    - `"single"`: `K <= 1` with non-`"full"` visibility.

    Args:
        graph_or_relations: `PredictionGraph` or non-empty sequence of `PredictionRelation`s.

    Returns:
        Ordered list of `ExecutionPlan` objects (one per 2D/`None` group, one per 3D relation).
    """
    graph = (
        graph_or_relations
        if isinstance(graph_or_relations, PredictionGraph)
        else PredictionGraph(tuple(graph_or_relations))
    )
    plans: list[ExecutionPlan] = []
    for group in graph.batch_groups():
        first = group[0]
        vis = first.visibility
        ctx_reads_tgt = bool(first.context_reads_target)
        has_separate_prefix = (
            first.source != first.target
            or first.source_indices is not None
            or first.target_indices is not None
        )
        if first.target_indices is not None and first.target_indices.ndim == 3:
            subgroups, num_branches = [(r,) for r in group], first.target_indices.size(1)
        else:
            subgroups, num_branches = [group], len(group)
        for sub in subgroups:
            # Identity check avoids GPU sync and runtime tensor comparison (see AGENTS.md).
            same_src = all(r.source_indices is sub[0].source_indices for r in sub)
            can_share = (
                num_branches > 1
                and vis in ("isolated", "causal")
                and not ctx_reads_tgt
                and same_src
            )
            if can_share:
                strategy = "shared_prefix"
            elif vis == "full":
                strategy = "joint" if same_src else "folded_batch"
            else:
                strategy = "folded_batch" if num_branches > 1 else "single"
            plans.append(
                ExecutionPlan(
                    relations=sub,
                    strategy=strategy,
                    visibility=vis,
                    context_reads_target=ctx_reads_tgt,
                    can_share_prefix=can_share,
                    can_skip_final_prefix_mlp=has_separate_prefix,
                    causal_prefix=vis == "causal",
                    causal_branches=vis == "causal",
                    stop_gradient_target=first.stop_gradient_target,
                    stat_axes=first.stat_axes,
                )
            )
    return plans


@dataclass(frozen=True)
class ReusePlan:
    """Unified semantic reuse analysis derived from a `PredictionGraph`.

    Attributes:
        encode_order: Ordered unique representation nodes to encode once per step.
        grad_nodes: Nodes that require autograd (used as a source or differentiable target);
            remaining nodes in `encode_order` appear exclusively as stop-gradient targets.
        projection_groups: Groups of relation names sharing the same `source` node that can reuse
            local pre-masking projections (e.g. patch/tubelet embeddings) even across distinct
            `source_indices`.
        execution_plans: Ordered legal `ExecutionPlan`s derived from `plan_execution(graph)`
            (empty when `include_plans=False`).
    """

    encode_order: tuple[str, ...]
    grad_nodes: frozenset[str]
    projection_groups: tuple[tuple[str, ...], ...]
    execution_plans: tuple[ExecutionPlan, ...]


def analyze_reuse(
    graph_or_relations: PredictionGraph | Sequence[PredictionRelation],
    *,
    include_plans: bool = True,
) -> ReusePlan:
    """Derive encoding, local-projection, and branch-execution reuse from graph semantics.

    Performs pure semantic analysis with zero runtime tensor comparisons:
    - `encode_order`: unique nodes from `graph.nodes()` in first-appearance order.
    - `grad_nodes`: any node referenced as a `source` or a target with
      `stop_gradient_target=False` requires autograd; remaining nodes in `encode_order` are
      stop-gradient targets only.
    - `projection_groups`: partitions relation names by `rel.source` in first-appearance order so
      local pre-masking projections can run once per source node.
    - `execution_plans`: `tuple(plan_execution(graph))` when `include_plans=True`, else `()`.

    Args:
        graph_or_relations: `PredictionGraph` or non-empty sequence of `PredictionRelation`s.
        include_plans: Whether to compute `execution_plans` via `plan_execution(graph)`
            (default `True`). Set `False` when only encoding/projection reuse is needed.

    Returns:
        `ReusePlan` summarizing all legal reuse opportunities across the graph.
    """
    graph = (
        graph_or_relations
        if isinstance(graph_or_relations, PredictionGraph)
        else PredictionGraph(tuple(graph_or_relations))
    )
    encode_order = graph.nodes()
    grad_set: set[str] = set()
    by_source: dict[str, list[str]] = {}
    for rel in graph.relations:
        grad_set.add(rel.source)
        if not rel.stop_gradient_target:
            grad_set.add(rel.target)
        by_source.setdefault(rel.source, []).append(rel.name)
    return ReusePlan(
        encode_order=encode_order,
        grad_nodes=frozenset(grad_set),
        projection_groups=tuple(tuple(names) for names in by_source.values()),
        execution_plans=tuple(plan_execution(graph)) if include_plans else (),
    )


def _plan_branch_shape(
    plan: ExecutionPlan, batch_size: int, prefix_len: int, branch_len: int
) -> tuple[int, int]:
    """Validate `plan` against `(batch_size, prefix_len, branch_len)`.

    Returns:
        Tuple `(num_sequences, num_branches)` where 3D `(B, K, M)` target indices yield
        `(len(plan.relations), K)`, and 2D/None target indices yield `(1, len(plan.relations))`
        when all relations share one `source` name and `source_indices` object, else
        `(len(plan.relations), 1)`.
    """
    if not isinstance(plan, ExecutionPlan):
        raise TypeError(f"Expected ExecutionPlan, got {type(plan).__name__}.")
    if not plan.relations:
        raise ValueError("ExecutionPlan.relations must be non-empty.")

    first = plan.relations[0]
    src_idx = first.source_indices
    tgt_idx = first.target_indices
    if src_idx is not None and src_idx.shape != (batch_size, prefix_len):
        raise ValueError(
            f"source_indices shape {tuple(src_idx.shape)} does not match "
            f"({batch_size}, {prefix_len})."
        )
    if tgt_idx is not None and tgt_idx.ndim == 3:
        if (tgt_idx.shape[0], tgt_idx.shape[2]) != (batch_size, branch_len):
            raise ValueError(
                f"target_indices shape {tuple(tgt_idx.shape)} does not match "
                f"({batch_size}, K, {branch_len})."
            )
        return len(plan.relations), tgt_idx.shape[1]
    if tgt_idx is not None and tgt_idx.shape != (batch_size, branch_len):
        raise ValueError(
            f"target_indices shape {tuple(tgt_idx.shape)} does not match "
            f"({batch_size}, {branch_len})."
        )

    same_source = all(
        rel.source == first.source and rel.source_indices is src_idx for rel in plan.relations
    )
    return (1, len(plan.relations)) if same_source else (len(plan.relations), 1)


def visibility_attention_mask(
    context_len: int,
    target_lens: int | Sequence[int],
    *,
    visibility: str,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a `(L, L)` boolean attention mask (`True` = allowed) for PyTorch SDPA.

    The packed sequence layout is `[context (Mc), target_0 (Mt_0), ..., target_{K-1} (Mt_{K-1})]`
    with `L = Mc + sum(Mt_k)`:
    - `"full"`: every token attends to every token.
    - `"causal"`: causal attention over the shared context prefix (`q >= k`) and causally within
      each target branch (`branch_b` sees the context prefix and its own past steps `<= t`, never
      future steps or sibling branches). Reduces to standard lower-triangular `torch.tril` for a
      single target sequence (`K = 1`).
    - `"isolated"`: context tokens attend only to context tokens (preventing cross-target leaks
      through shared context in deeper layers), while each target block `k` attends to context
      and to itself, never to sibling target blocks `j != k`.

    Args:
        context_len: Number of leading context tokens `Mc >= 0`.
        target_lens: Single target block length `Mt` or sequence of block lengths `(Mt_0, ...)`.
        visibility: One of `"full"`, `"isolated"`, `"causal"`.
        device: Target device for the returned bool tensor.

    Returns:
        Boolean tensor of shape `(L, L)` where `mask[q, k]` is True iff query `q` may attend to `k`.
    """
    if context_len < 0:
        raise ValueError(f"context_len must be >= 0, got {context_len}.")
    if visibility not in VALID_VISIBILITIES:
        raise ValueError(
            f"Unknown visibility={visibility!r}; expected one of {VALID_VISIBILITIES}."
        )
    lens = (int(target_lens),) if isinstance(target_lens, int) else tuple(int(n) for n in target_lens)
    if any(n < 0 for n in lens):
        raise ValueError(f"target_lens entries must be >= 0, got {lens}.")
    total = context_len + sum(lens)
    if total == 0:
        raise ValueError("Total sequence length (context_len + sum(target_lens)) must be > 0.")

    if visibility == "full":
        return torch.ones((total, total), dtype=torch.bool, device=device)

    mask = torch.zeros((total, total), dtype=torch.bool, device=device)
    mask[:, :context_len] = True
    if len(lens) > 1 and len(set(lens)) == 1 and lens[0] > 0:
        # Group the target axes as (K, M, K, M). One fill covers all K diagonal blocks.
        k, m = len(lens), lens[0]
        targets = mask[context_len:, context_len:].view(k, m, k, m)
        targets.diagonal(dim1=0, dim2=2).fill_(True)
    else:
        offset = context_len
        for block_len in lens:
            end = offset + block_len
            mask[offset:end, offset:end] = True
            offset = end
    return mask.tril_() if visibility == "causal" else mask


@dataclass(frozen=True)
class VisibilityCheck:
    """Result of checking whether perturbing forbidden inputs affects outputs or gradients."""

    max_output_delta: float
    max_grad_delta: float | None
    passed: bool


def _prepare_grad_input(inputs: tuple[Any, ...], index: int) -> tuple[tuple[Any, ...], torch.Tensor]:
    if not 0 <= index < len(inputs):
        raise IndexError(f"grad_input_index={index} out of range for {len(inputs)} inputs.")
    item = inputs[index]
    if not isinstance(item, torch.Tensor) or not item.is_floating_point():
        raise TypeError(
            f"inputs[{index}] must be a floating-point Tensor when grad_input_index is set."
        )
    leaf = item.detach().clone().requires_grad_(True)
    rebuilt = tuple(leaf if i == index else v for i, v in enumerate(inputs))
    return rebuilt, leaf


def check_visibility(
    fn: Callable[..., torch.Tensor],
    base_inputs: tuple[Any, ...],
    perturbed_inputs: tuple[Any, ...],
    *,
    grad_input_index: int | None = None,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> VisibilityCheck:
    """Check whether perturbing forbidden inputs leaves `fn`'s output and input gradient unchanged.

    Uses a deterministic non-zero probe target so the gradient test remains sensitive even if `fn`
    outputs zeros or is affine in the probed input.

    Args:
        fn: Callable taking `*inputs` and returning the prediction tensor to inspect.
        base_inputs: Tuple of reference inputs.
        perturbed_inputs: Tuple of inputs with only forbidden entries perturbed.
        grad_input_index: Optional index in `inputs` whose floating-point gradient is also compared.
        atol: Absolute tolerance for `torch.allclose`.
        rtol: Relative tolerance for `torch.allclose`.

    Returns:
        `VisibilityCheck(max_output_delta, max_grad_delta, passed)`.
    """
    if len(base_inputs) != len(perturbed_inputs):
        raise ValueError(
            f"base_inputs ({len(base_inputs)}) and perturbed_inputs ({len(perturbed_inputs)}) "
            "must have the same length."
        )

    if grad_input_index is None:
        with torch.no_grad():
            out_base = fn(*base_inputs)
            out_pert = fn(*perturbed_inputs)
        if out_base.shape != out_pert.shape:
            raise ValueError(
                f"Output shape changed under perturbation: {tuple(out_base.shape)} vs {tuple(out_pert.shape)}."
            )
        max_out = float((out_base.float() - out_pert.float()).abs().max().item())
        passed = bool(torch.allclose(out_base.float(), out_pert.float(), rtol=rtol, atol=atol))
        return VisibilityCheck(max_output_delta=max_out, max_grad_delta=None, passed=passed)

    b_inputs, b_leaf = _prepare_grad_input(base_inputs, grad_input_index)
    p_inputs, p_leaf = _prepare_grad_input(perturbed_inputs, grad_input_index)

    out_base = fn(*b_inputs)
    out_pert = fn(*p_inputs)
    if out_base.shape != out_pert.shape:
        raise ValueError(
            f"Output shape changed under perturbation: {tuple(out_base.shape)} vs {tuple(out_pert.shape)}."
        )

    gen = torch.Generator(device="cpu").manual_seed(0)
    probe = torch.randn(out_base.shape, generator=gen, dtype=torch.float32).to(out_base.device)
    loss_base = 0.5 * (out_base.float() - probe).square().sum()
    loss_pert = 0.5 * (out_pert.float() - probe).square().sum()
    (grad_base,) = torch.autograd.grad(loss_base, b_leaf, allow_unused=True)
    (grad_pert,) = torch.autograd.grad(loss_pert, p_leaf, allow_unused=True)
    if grad_base is None:
        grad_base = torch.zeros_like(b_leaf)
    if grad_pert is None:
        grad_pert = torch.zeros_like(p_leaf)

    max_out = float((out_base.detach().float() - out_pert.detach().float()).abs().max().item())
    max_grad = float((grad_base.float() - grad_pert.float()).abs().max().item())
    out_ok = bool(
        torch.allclose(out_base.detach().float(), out_pert.detach().float(), rtol=rtol, atol=atol)
    )
    grad_ok = bool(torch.allclose(grad_base.float(), grad_pert.float(), rtol=rtol, atol=atol))
    return VisibilityCheck(
        max_output_delta=max_out,
        max_grad_delta=max_grad,
        passed=out_ok and grad_ok,
    )


@dataclass(frozen=True)
class EquivalenceCheck:
    """Numerical comparison between a reference step and an optimized execution of the same task."""

    max_output_delta: float
    max_loss_delta: float
    max_grad_delta: float
    passed: bool


def check_step_equivalence(
    ref_step: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    opt_step: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    params: Sequence[torch.Tensor],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> EquivalenceCheck:
    """Compare two executions on output, loss, and parameter gradient presence/values.

    Use differentiable scalar losses and identical initial state for both calls.
    The check leaves parameter `.grad` intact. It does not run the optimizer or reset buffers.
    Missing gradients (`None`) and zero-tensor gradients are treated as unequal
    (`passed=False`, `max_grad_delta=inf`) because AdamW skips `grad=None` but decays zero grads.

    Args:
        ref_step: Zero-arg callable returning `(output, scalar_loss)` for the reference step.
        opt_step: Zero-arg callable returning `(output, scalar_loss)` for the alternate step.
        params: Parameters and input tensors whose gradients are compared.
        atol: Absolute tolerance for `torch.allclose`.
        rtol: Relative tolerance for `torch.allclose`.

    Returns:
        `EquivalenceCheck(max_output_delta, max_loss_delta, max_grad_delta, passed)`.
    """
    tracked = tuple(p for p in params if p.requires_grad)

    def _run(
        step_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor | None, ...]]:
        out, loss = step_fn()
        grads = torch.autograd.grad(loss, tracked, allow_unused=True) if tracked else ()
        return out.detach().float(), loss.detach().float(), grads

    ref_out, ref_loss, ref_grads = _run(ref_step)
    opt_out, opt_loss, opt_grads = _run(opt_step)
    if ref_out.shape != opt_out.shape:
        raise ValueError(
            f"Output shapes differ: {tuple(ref_out.shape)} vs {tuple(opt_out.shape)}."
        )

    max_out = float((ref_out - opt_out).abs().max().item())
    max_loss = float((ref_loss - opt_loss).abs().item())
    out_ok = bool(torch.allclose(ref_out, opt_out, rtol=rtol, atol=atol))
    loss_ok = bool(torch.allclose(ref_loss, opt_loss, rtol=rtol, atol=atol))

    max_grad = 0.0
    grad_ok = True
    for g_ref, g_opt in zip(ref_grads, opt_grads, strict=True):
        if g_ref is None or g_opt is None:
            if g_ref is not g_opt:
                return EquivalenceCheck(max_out, max_loss, math.inf, False)
            continue
        diff = (g_ref - g_opt).abs().max().item()
        max_grad = max(max_grad, diff)
        grad_ok = grad_ok and torch.allclose(g_ref, g_opt, rtol=rtol, atol=atol)

    return EquivalenceCheck(
        max_output_delta=max_out,
        max_loss_delta=max_loss,
        max_grad_delta=max_grad,
        passed=out_ok and loss_ok and grad_ok,
    )
