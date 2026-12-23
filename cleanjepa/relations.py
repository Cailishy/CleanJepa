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

    def __post_init__(self) -> None:
        for field_name in ("name", "source", "target"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string, got {value!r}.")
        if self.visibility not in VALID_VISIBILITIES:
            raise ValueError(
                f"Unknown visibility={self.visibility!r}; expected one of {VALID_VISIBILITIES}."
            )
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
        visibility, stop_gradient_target)` and matching shapes for `source_indices`,
        `target_indices`, and `condition`. Order of first appearance is preserved. Matching shapes
        alone do not establish that a prefix can be shared or that batching preserves semantics.
        """
        buckets: dict[tuple[Any, ...], list[PredictionRelation]] = {}
        for rel in self.relations:
            key = (
                rel.source,
                rel.target,
                rel.group,
                rel.visibility,
                rel.stop_gradient_target,
                _tensor_shape_key(rel.source_indices),
                _tensor_shape_key(rel.target_indices),
                _tensor_shape_key(rel.condition),
            )
            buckets.setdefault(key, []).append(rel)
        return [tuple(items) for items in buckets.values()]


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
    if visibility == "causal":
        if context_len > 0:
            mask[:context_len, :context_len] = torch.tril(
                torch.ones((context_len, context_len), dtype=torch.bool, device=device)
            )
        offset = context_len
        for branch_len in lens:
            end = offset + branch_len
            if context_len > 0:
                mask[offset:end, :context_len] = True
            if branch_len > 0:
                mask[offset:end, offset:end] = torch.tril(
                    torch.ones((branch_len, branch_len), dtype=torch.bool, device=device)
                )
            offset = end
        return mask

    if context_len > 0:
        mask[:context_len, :context_len] = True
    offset = context_len
    for block_len in lens:
        end = offset + block_len
        if context_len > 0:
            mask[offset:end, :context_len] = True
        mask[offset:end, offset:end] = True
        offset = end
    return mask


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
