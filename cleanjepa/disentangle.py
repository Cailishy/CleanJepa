"""Post-hoc disentanglement of a frozen JEPA representation: DSReg and SplitJEPA block recovery.

LeJEPA's SIGReg makes a representation of a Gaussian latent world identifiable only up to a
rotation, `h(z) = Q z`. The functions here pick a rotation of a frozen, whitened representation
with no decoder, reconstruction, or labels.

- DSReg (Dependency-Sparsity Regularization; Zheng, Klindt, Balestriero, Schoelkopf, "DSReg:
  Provably Recovering Individual World Latents without Reconstruction", arXiv:2610.09457):
  estimate the local Jacobians `dx/dh` of the observations with respect to the representation
  (`local_jacobians`), and choose the rotation `R` that makes the rotated Jacobians `B R^T`
  sparsest in the l1 sense (`l1_criterion`, `fit_rotation`). When no two latents affect exactly
  the same observed variables (Structural Diversity), `z_tilde = R h` recovers each latent up to
  sign and permutation; latents whose footprints coincide are recovered only up to a rotation
  among themselves.
- SplitJEPA block recovery (Hua, Liu, Zhao, Zheng, "SplitJEPA: Learning Invariant and Variant
  Latent Worlds without Reconstruction", arXiv:2610.12349): given matched pairs that share the
  invariant latents `z_H` and differ in the variant latents `z_L`, the pair differences of the
  whitened representation vary only along the variant subspace. The eigenvectors of their
  covariance, smallest variance first, give a rotation whose leading columns span the invariant
  block (`fit_block_rotation`). When the variant latents vary in every direction across pairs
  (full-rank variation), the two blocks are identified up to an orthogonal transformation within
  each; `block_recovery` scores them.

`cleanjepa.DSReg` trains the DSReg rotation alongside the encoder instead (the paper's joint
schedule, `train_wm.py --dsreg`); it reuses `local_jacobians`, `l1_criterion`, and `fit_rotation`.
SplitJEPA's training objective, with invariant and variant heads, is `train_wm.py --splitjepa`.
`latent_mcc` and `block_recovery` score recovery against known latents, as the papers do. Samples are rows
throughout: `h: (n, d)`, `x: (n, p)`, and a rotation `R: (d, d)` maps `h` to `h @ R.T`.
"""

from __future__ import annotations

import math

import torch


def whiten(
    h: torch.Tensor, eps: float = 1e-6, dims: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centre and whiten a representation with its sample covariance, in float64.

    With `dims=None` this is ZCA whitening, `W = Cov(h)^{-1/2}` (symmetric), so the whitened
    coordinates stay as close as possible to the original ones. With `dims=m` it keeps only the
    top-`m` principal directions, `W = V_m diag(lambda_m)^{-1/2}` of shape `(d, m)`: use it when
    `d` exceeds the number of latents, so that directions carrying no state are not amplified to
    unit variance. Eigenvalues below `eps` are raised to `eps` in both cases.

    Args:
        h: (n, d) samples of the representation, n >= 2.
        eps: Floor for the covariance eigenvalues.
        dims: Number of principal directions to keep (1 <= dims <= d), or None for all (ZCA).

    Returns:
        h_white: (n, d') whitened samples, `(h - mean) @ W`, with d' = dims or d.
        mean: (d,) sample mean.
        W: (d, d') whitening matrix; map new samples with `(h_new - mean) @ W`.
        All three are in the dtype and on the device of `h`.
    """
    if h.ndim != 2 or h.size(0) < 2:
        raise ValueError(f"Expected h of shape (n, d) with n >= 2, got {tuple(h.shape)}")
    d = h.size(1)
    if dims is not None and not 1 <= dims <= d:
        raise ValueError(f"dims={dims} must be in [1, {d}]")
    # Run FP64 eigendecomposition on CPU so MPS (which lacks float64/eigh) works cleanly.
    h64 = h.detach().to(device="cpu", dtype=torch.float64)
    mean = h64.mean(dim=0)
    centered = h64 - mean
    cov = centered.T @ centered / (h64.size(0) - 1)
    evals, evecs = torch.linalg.eigh(cov)  # Ascending eigenvalues.
    inv_sqrt = evals.clamp_min(eps).rsqrt()
    if dims is None:
        W = (evecs * inv_sqrt) @ evecs.T
    else:
        # Top-`dims` directions, largest variance first.
        W = (evecs * inv_sqrt)[:, -dims:].flip(-1)
    return (
        (centered @ W).to(device=h.device, dtype=h.dtype),
        mean.to(device=h.device, dtype=h.dtype),
        W.to(device=h.device, dtype=h.dtype),
    )


def local_jacobians(
    h: torch.Tensor,
    x: torch.Tensor,
    k: int = 32,
    ridge: float = 1e-3,
    chunk_size: int = 256,
    anchors: torch.Tensor | None = None,
) -> torch.Tensor:
    """Local Jacobians `dx/dh` by ridge regression over nearest neighbours.

    For each anchor `i`, regress `x_j - x_i` on `h_j - h_i` over the `k` nearest neighbours `j`
    of `h_i` in representation space (the anchor itself excluded). The neighbourhood must hold
    more than `d` points for the regression to be determined without the ridge.

    Args:
        h: (n, d) whitened representation.
        x: (n, p) observations `h` was computed from.
        k: Neighbours per anchor (capped at n - 1).
        ridge: Ridge penalty on the regression coefficients.
        chunk_size: Anchors per batch; bounds the (chunk, n) distance matrix.
        anchors: Optional (m,) row indices of the anchors; every row by default. Neighbours are
            searched among all n rows either way.

    Returns:
        (m, p, d) Jacobians `B_i` (m = n by default), with `x_j - x_i ~= B_i (h_j - h_i)`.
    """
    if h.ndim != 2 or x.ndim != 2 or h.size(0) != x.size(0):
        raise ValueError(f"Expected h (n, d) and x (n, p), got {tuple(h.shape)} and {tuple(x.shape)}")
    h = h.detach()
    x = x.detach().to(device=h.device, dtype=h.dtype)
    n, d = h.shape
    if k < 1:
        raise ValueError(f"k={k} must be >= 1")
    k = min(k, n - 1)
    if anchors is None:
        anchors = torch.arange(n, device=h.device)
    anchors = anchors.to(h.device)
    eye = torch.eye(d, device=h.device, dtype=h.dtype)
    out = []
    for chunk in anchors.split(chunk_size):
        dist = torch.cdist(h[chunk], h)  # (c, n)
        rows = torch.arange(chunk.numel(), device=h.device)
        dist[rows, chunk] = math.inf  # Exclude the anchor; duplicates of it stay eligible.
        idx = dist.topk(k, dim=1, largest=False).indices  # (c, k)
        dh = h[idx] - h[chunk, None]  # (c, k, d)
        dx = x[idx] - x[chunk, None]  # (c, k, p)
        gram = dh.transpose(1, 2) @ dh + ridge * eye  # (c, d, d)
        coef = torch.linalg.solve(gram, dh.transpose(1, 2) @ dx)  # (c, d, p)
        out.append(coef.transpose(1, 2))  # (c, p, d)
    return torch.cat(out, dim=0)


def l1_criterion(jacobians: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """DSReg's sparsity criterion: the mean absolute entry of `dx/d(R h) = B R^T`.

    Args:
        jacobians: (n, p, d) local Jacobians `dx/dh` (`local_jacobians`).
        rotation: (d, d) orthogonal `R`, or (r, d, d) for r rotations at once.

    Returns:
        Scalar, or (r,) for a batch of rotations.
    """
    if rotation.ndim == 2:
        return (jacobians @ rotation.T).abs().mean()
    rotated = jacobians.unsqueeze(0) @ rotation.transpose(1, 2).unsqueeze(1)  # (r, n, p, d)
    return rotated.abs().flatten(1).mean(dim=1)


def random_rotation(
    d: int,
    generator: torch.Generator | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Haar-distributed orthogonal matrix: QR of a Gaussian matrix with sign correction.

    Args:
        d: Matrix size.
        generator: Optional generator for the Gaussian draw; it must be on `device`.
        dtype: Output dtype (default: torch's default dtype).
        device: Output device (default: CPU).

    Returns:
        (d, d) orthogonal matrix.
    """
    q, r = torch.linalg.qr(torch.randn(d, d, generator=generator, dtype=dtype, device=device))
    # Fixing the signs of R's diagonal makes the distribution of Q exactly Haar.
    signs = torch.sign(r.diagonal())
    signs[signs == 0] = 1.0
    return q * signs


def fit_rotation(
    jacobians: torch.Tensor,
    steps: int = 3000,
    lr: float = 1e-2,
    restarts: int = 12,
    max_grad_norm: float = 10.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Fit the DSReg rotation: minimise `l1_criterion` over the orthogonal group.

    Each restart parametrises `R = exp(A - A^T) R_0` with `A` starting at zero and runs Adam on
    `A`, clipping each restart's gradient norm at `max_grad_norm`. The first restart starts at
    `R_0 = I`, the others at Haar-random rotations drawn from `generator`. All restarts run as one
    batch; Adam is elementwise and the clipping is per restart, so each follows the same path it
    would alone. The identity is kept unless a restart ends with a lower criterion.

    Args:
        jacobians: (n, p, d) local Jacobians `dx/dh` (`local_jacobians`).
        steps: Adam steps per restart.
        lr: Adam learning rate.
        restarts: Number of starts, the identity included (>= 1).
        max_grad_norm: Gradient-norm clip, per restart.
        generator: Seeds the random starts; the starts are drawn on its device (CPU if None)
            and moved to the Jacobians' device.

    Returns:
        rotation: (d, d) orthogonal `R`; the DSReg representation is `h @ R.T`.
        info: `criterion_before` (at the identity) and `criterion_after` (at `R`).
    """
    if restarts < 1:
        raise ValueError(f"restarts={restarts} must be >= 1")
    jac = jacobians.detach()
    d = jac.size(-1)
    kw = {"dtype": jac.dtype, "device": jac.device}
    eye = torch.eye(d, **kw)
    with torch.no_grad():
        before = l1_criterion(jac, eye).item()
    starts = [eye]
    start_device = generator.device if generator is not None else torch.device("cpu")
    for _ in range(restarts - 1):
        starts.append(random_rotation(d, generator, dtype=jac.dtype, device=start_device).to(jac.device))
    start = torch.stack(starts)  # (r, d, d)

    raw = torch.zeros(restarts, d, d, **kw, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=lr)
    for _ in range(steps):
        rotation = torch.linalg.matrix_exp(raw - raw.transpose(1, 2)) @ start
        # One restart at a time: the batched (r, n, p, d) product would multiply peak memory by r.
        loss = torch.stack([l1_criterion(jac, rotation[i]) for i in range(restarts)])  # (r,)
        opt.zero_grad(set_to_none=False)
        # Restarts do not interact, so the gradient of the sum is each restart's own gradient.
        loss.sum().backward()
        with torch.no_grad():
            grad = torch.nan_to_num(raw.grad, nan=0.0, posinf=0.0, neginf=0.0)
            norm = grad.flatten(1).norm(dim=1)  # (r,)
            scale = (max_grad_norm / (norm + 1e-6)).clamp(max=1.0)
            raw.grad.copy_(grad * scale[:, None, None])
        opt.step()

    with torch.no_grad():
        rotation = torch.linalg.matrix_exp(raw - raw.transpose(1, 2)) @ start
        scores = torch.stack([l1_criterion(jac, rotation[i]) for i in range(restarts)])
        scores = torch.where(torch.isfinite(scores), scores, math.inf)
        best = int(scores.argmin())
        if scores[best].item() < before:
            return rotation[best].clone(), {"criterion_before": before, "criterion_after": scores[best].item()}
    return eye, {"criterion_before": before, "criterion_after": before}


def _max_assignment(score: list[list[float]]) -> list[int]:
    """Columns maximising the total score with each row matched to a distinct column.

    The Hungarian algorithm (shortest augmenting paths with potentials), O(n^2 m), for an n x m
    score with n <= m. Returns the column of each row. Keeps the library free of SciPy.
    """
    n, m = len(score), len(score[0])
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    match, way = [0] * (m + 1), [0] * (m + 1)  # match[j]: row (1-based) on column j; 0 = free.
    for i in range(1, n + 1):
        match[0], j0 = i, 0
        minv, used = [math.inf] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = match[j0], math.inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = -score[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    cols = [0] * n
    for j in range(1, m + 1):
        if match[j]:
            cols[match[j] - 1] = j - 1
    return cols


@torch.no_grad()
def latent_mcc(z: torch.Tensor, h: torch.Tensor, eps: float = 1e-8) -> float:
    """Mean correlation coefficient: mean |Pearson r| after matching latents to coordinates.

    Each latent (column of `z`) is matched to a distinct coordinate (column of `h`) so the summed
    absolute correlation is largest (Hungarian algorithm), and the matched absolute correlations
    are averaged over the latents. It is 1 exactly when every latent is an affine function of its
    own coordinate. With d > m the unmatched coordinates are ignored, so it scores whether each
    latent has a coordinate of its own, not whether the other coordinates are free of state.

    Args:
        z: (n, m) true latents.
        h: (n, d) representation, d >= m.

    Returns:
        MCC in [0, 1].
    """
    if z.ndim != 2 or h.ndim != 2 or z.size(0) != h.size(0) or h.size(1) < z.size(1):
        raise ValueError(f"Expected z (n, m) and h (n, d) with d >= m, got {tuple(z.shape)} and {tuple(h.shape)}")
    # Compute FP64 post-hoc statistics on CPU so MPS (which lacks float64/eigh/lstsq) works cleanly.
    z = z.detach().cpu().to(torch.float64)
    h = h.detach().cpu().to(torch.float64)
    zs = (z - z.mean(0)) / z.std(0).clamp_min(eps)
    hs = (h - h.mean(0)) / h.std(0).clamp_min(eps)
    corr = (zs.T @ hs / (z.size(0) - 1)).abs().clamp(max=1.0)  # (m, d)
    cols = _max_assignment(corr.tolist())
    return corr[torch.arange(z.size(1)), torch.tensor(cols)].mean().item()


@torch.no_grad()
def linear_r2(x_train: torch.Tensor, y_train: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor) -> float:
    """Held-out R^2 of the least-squares affine map from `x` to `y`, pooled over the outputs.

    Args:
        x_train, x_test: (n, a) and (n', a) inputs.
        y_train, y_test: (n, b) and (n', b) targets.

    Returns:
        `1 - SS_res / SS_tot` on the test set, with `SS_tot` around the test mean.
    """
    def design(x: torch.Tensor) -> torch.Tensor:
        x = x.detach().cpu().to(torch.float64)
        return torch.cat([x, torch.ones(x.size(0), 1, dtype=x.dtype)], dim=1)

    coef = torch.linalg.lstsq(design(x_train), y_train.detach().cpu().to(torch.float64)).solution
    y = y_test.detach().cpu().to(torch.float64)
    residual = (y - design(x_test) @ coef).square().sum()
    total = (y - y.mean(0)).square().sum().clamp_min(1e-12)
    return (1 - residual / total).item()


def fit_block_rotation(h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
    """SplitJEPA's block rotation from matched pairs of a whitened representation.

    `h_a[i]` and `h_b[i]` encode two observations that share the invariant latents and differ in
    the variant ones. The rotation's columns are the eigenvectors of the covariance of the
    centred differences `h_a - h_b`, in ascending order of variance: the leading `d_H` columns of
    `h @ rotation` form the invariant block, the rest the variant block. Choosing `d_H` is the
    caller's; a gap in the difference variances marks it.

    Args:
        h_a: (n, d) whitened representation of the first observations (see `whiten`).
        h_b: (n, d) of their matched partners, mapped with the same whitening.

    Returns:
        (d, d) orthogonal rotation, in the dtype of `h_a`.
    """
    if h_a.ndim != 2 or h_a.shape != h_b.shape or h_a.size(0) < 2:
        raise ValueError(f"Expected h_a and h_b of the same shape (n, d), n >= 2, got {tuple(h_a.shape)} and {tuple(h_b.shape)}")
    delta = (h_a.detach() - h_b.detach()).cpu().to(torch.float64)
    delta = delta - delta.mean(dim=0)
    _, evecs = torch.linalg.eigh(delta.T @ delta / (delta.size(0) - 1))  # Ascending eigenvalues.
    return evecs.to(h_a.dtype).to(h_a.device)


@torch.no_grad()
def block_recovery(
    z_train: torch.Tensor,
    h_train: torch.Tensor,
    z_test: torch.Tensor,
    h_test: torch.Tensor,
    num_invariant: int,
    h_invariant: int | None = None,
) -> dict[str, float]:
    """SplitJEPA's block-recovery metrics on held-out samples.

    The first `num_invariant` columns of `z` are the invariant latents and the first `h_invariant`
    columns of `h` the invariant block (e.g. `h @ fit_block_rotation(...)`, or the `z_H` head of
    a SplitJEPA model); the rest are the variant latents and block. The affine map `h ~= A z + b`
    is fitted on the training samples.

    Args:
        z_train, z_test: (n, m) and (n', m) true latents.
        h_train, h_test: (n, d) and (n', d) representation, d >= m.
        num_invariant: m_H, with 1 <= m_H < m.
        h_invariant: d_H, width of the invariant block of `h`, with 1 <= d_H < d (default m_H).

    Returns:
        `global_r2`: held-out R^2 of `A z + b` for `h`.
        `invariant_r2`, `variant_r2`: held-out R^2 of each latent block from its own block of `h`.
        `a12_fro`: Frobenius norm of `A[:d_H, m_H:]`, the variant latents leaking into the
            invariant block; `a21_fro`: of `A[d_H:, :m_H]`, the reverse. Lower is better.
        `block_purity`: share of `A`'s squared norm outside those two blocks. Higher is better.
    """
    k, kh = num_invariant, num_invariant if h_invariant is None else h_invariant
    if not 1 <= k < z_train.size(1) or not 1 <= kh < h_train.size(1):
        raise ValueError(f"num_invariant={k} and h_invariant={kh} must leave both blocks non-empty")
    z_tr = z_train.detach().cpu().to(torch.float64)
    h_tr = h_train.detach().cpu().to(torch.float64)
    ones = torch.ones(z_tr.size(0), 1, dtype=torch.float64)
    A = torch.linalg.lstsq(torch.cat([z_tr, ones], dim=1), h_tr).solution[:-1].T  # (d, m)
    a12, a21 = A[:kh, k:], A[kh:, :k]
    cross = a12.square().sum() + a21.square().sum()
    return {
        "global_r2": linear_r2(z_train, h_train, z_test, h_test),
        "invariant_r2": linear_r2(h_train[:, :kh], z_train[:, :k], h_test[:, :kh], z_test[:, :k]),
        "variant_r2": linear_r2(h_train[:, kh:], z_train[:, k:], h_test[:, kh:], z_test[:, k:]),
        "a12_fro": a12.norm().item(),
        "a21_fro": a21.norm().item(),
        "block_purity": (1 - cross / A.square().sum().clamp_min(1e-12)).item(),
    }
