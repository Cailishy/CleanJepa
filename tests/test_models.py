"""Model building blocks: encoders, world model, projector, pooling, masked and V-JEPA 2-AC predictors."""

import math

import pytest
import torch
from helpers import TINY_MODEL, _load_recipe, _tiny_encoder, _toy_args, _train, rope_rotate

from cleanjepa import (
    ACPredictor,
    FrozenDINOv2Encoder,
    JEPAWorldModel,
    SIGReg,
    VideoViTEncoder,
    ViTEncoder,
    VJEPA2ACWorldModel,
    build_planner,
)
from cleanjepa.checkpoint import load_world_model
from cleanjepa.models import MaskedPredictor, build_encoder, register_encoder
from cleanjepa.models.ac_predictor import block_causal_mask
from cleanjepa.models.encoders import ENCODERS
from cleanjepa.models.predictor import ARPredictor, rep_relu
from cleanjepa.models.vit import TransformerBlock


@pytest.mark.parametrize("video", [False, True])
def test_last_blocks_match_individually_normalized_features(video):
    kwargs = dict(img_size=16, patch_size=8, embed_dim=24, depth=3, heads=2, num_register_tokens=2)
    if video:
        encoder = VideoViTEncoder(**kwargs, num_frames=4, pos_embed_type="rope")
        inputs = torch.randn(2, 3, 4, 16, 16)
    else:
        encoder = ViTEncoder(**kwargs)
        inputs = torch.randn(2, 3, 16, 16)
    encoder.eval()
    visible = torch.tensor([[0, 2], [1, 3]])
    options = {} if video else {"return_tokens": "patches"}
    captured = []
    hooks = [
        block.register_forward_hook(lambda _block, _inputs, output: captured.append(output))
        for block in encoder.blocks
    ]
    try:
        default = encoder(inputs, mask_indices=visible, **options)
    finally:
        for hook in hooks:
            hook.remove()

    start = encoder.num_register_tokens + (0 if video else encoder.num_prefix)
    expected = torch.cat([encoder.norm(x)[:, start:] for x in captured[-2:]], dim=-1)
    assert torch.equal(default, encoder(inputs, visible, n_last_blocks=1, **options))
    assert torch.equal(default, expected[..., -24:])
    assert torch.equal(encoder(inputs, visible, n_last_blocks=2, **options), expected)
    for invalid in (0, 4):
        with pytest.raises(ValueError, match="n_last_blocks"):
            encoder(inputs, n_last_blocks=invalid, **options)


def test_cls_world_model_sigreg():
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=4,
        embed_dim=32,
        history_size=3,
        representation="cls",
        head_mode="direct",
        predictor_depth=2,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    pixels = torch.randn(8, 4, 3, 28, 28)
    actions = torch.randn(8, 4, 4)

    emb = model.encode_pixels(pixels)
    assert emb.shape == (8, 4, 32)
    # encode_features returns the encoder output that the projector maps to these embeddings.
    feat, emb_again = model.encode_features(pixels)
    assert torch.equal(emb_again, emb)
    assert torch.equal(model.projector(feat.reshape(32, -1)).reshape(8, 4, 32), emb)
    act = model.encode_actions(actions)
    pred = model.predict(emb[:, :3], act[:, :3])
    assert pred.shape == (8, 3, 32)

    sigreg = SIGReg(num_proj=32)
    loss_pred = (pred - emb[:, 1:]).pow(2).mean()
    loss_sig = sigreg(emb)

    total = loss_pred + 0.09 * loss_sig
    total.backward()
    assert enc.patch_embed.weight.grad is not None


def test_patch_world_model_residual_and_framemean_sigreg():
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="patches",
        pool=2,
        head_mode="residual",
        predictor_depth=2,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    pixels = torch.randn(6, 3, 3, 28, 28)
    actions = torch.randn(6, 3, 2)

    emb = model.encode_pixels(pixels)
    assert emb.shape == (6, 3, 4, 32)  # 4x4 grid pooled by 2 -> 2x2 = 4 tokens
    pred = model.predict(emb[:, :2], model.encode_actions(actions[:, :2]))
    assert pred.shape == (6, 2, 4, 32)

    for mode in ("framemean", "per_position"):
        loss_sig = SIGReg(num_proj=32, token_mode=mode)(emb)
        assert loss_sig.ndim == 0 and torch.isfinite(loss_sig)

    # Verify Gauss-Hermite vs trapezoid SIGReg both detect collapse (> isotropic Gaussian)
    torch.manual_seed(0)
    iso = torch.randn(64, 32)
    collapsed = torch.zeros(64, 32)
    for quad, k in (("hermite", 7), ("trapezoid", 17)):
        reg = SIGReg(knots=k, num_proj=64, quadrature=quad)
        assert reg(collapsed).item() > reg(iso).item() * 2.0

    (pred.pow(2).mean() + SIGReg(num_proj=32)(emb)).backward()

    # Factorized space-time TokenPredictor smoke test
    model_fac = JEPAWorldModel(
        _tiny_encoder(),
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="patches",
        pool=2,
        head_mode="residual",
        predictor_depth=2,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
        factorized_predictor=True,
    )
    emb_f = model_fac.encode_pixels(pixels)
    pred_f = model_fac.predict(emb_f[:, :2], model_fac.encode_actions(actions[:, :2]))
    assert pred_f.shape == (6, 2, 4, 32)
    pred_f.pow(2).mean().backward()


def test_video_vit_and_frozen_dinov2_wrapper():
    vid_enc = VideoViTEncoder(num_frames=4, img_size=28, patch_size=7, tubelet_size=2, embed_dim=32, depth=2, heads=4)
    vid = torch.randn(2, 3, 4, 28, 28)
    out = vid_enc(vid)
    assert out.shape == (2, 2 * 4 * 4, 32)  # T/2 * H/7 * W/7 = 32 tubelets

    mask_idx = torch.arange(10).unsqueeze(0).expand(2, -1)
    assert vid_enc(vid, mask_indices=mask_idx).shape == (2, 10, 32)

    # Offline test of FrozenDINOv2Encoder with a custom ViT backbone (no network download)
    base = ViTEncoder(img_size=28, patch_size=14, embed_dim=32, depth=1, heads=4)
    frozen = FrozenDINOv2Encoder(img_size=28, backbone=base, embed_dim=32)
    assert all(not p.requires_grad for p in frozen.parameters())
    wm = JEPAWorldModel(
        frozen,
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="patches",
        pool=1,
        head_mode="direct",
        predictor_depth=1,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    emb = wm.encode_pixels(torch.randn(2, 3, 3, 28, 28))
    assert emb.shape == (2, 3, 4, 32)
    assert emb.requires_grad  # The projector stays trainable while the backbone is frozen.
    assert all(not p.requires_grad for p in wm.encoder.parameters())
    assert any(p.requires_grad for p in wm.predictor.parameters())


def test_pooling_rejects_dropped_patches():
    with pytest.raises(ValueError, match="pool"):
        JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, representation="patches", pool=3)
    with pytest.raises(ValueError, match="pool"):
        _tiny_encoder()(torch.randn(1, 3, 28, 28), return_tokens="patches", pool=3)
    with pytest.raises(ValueError, match="pool"):  # Masked tokens no longer form a full grid.
        _tiny_encoder()(torch.randn(1, 3, 28, 28), torch.arange(6)[None], return_tokens="patches", pool=2)


def test_no_projector_predicts_raw_frozen_features():
    frozen = FrozenDINOv2Encoder(img_size=28, backbone=_tiny_encoder(), embed_dim=32)
    kwargs = {"action_dim": 2, "representation": "patches", "pool": 1, "use_projector": False, **TINY_MODEL}
    model = JEPAWorldModel(frozen, embed_dim=32, **kwargs)
    pixels = torch.randn(2, 3, 3, 28, 28)
    emb = model.encode_pixels(pixels)
    assert not emb.requires_grad
    assert torch.equal(emb.flatten(0, 1), frozen(pixels.flatten(0, 1)))
    with pytest.raises(ValueError, match="embed_dim"):
        JEPAWorldModel(frozen, embed_dim=16, **kwargs)
    with pytest.raises(ValueError, match="relu_out"):
        JEPAWorldModel(frozen, embed_dim=32, relu_out=True, **kwargs)


def test_encoder_registry_dispatches_and_reports_errors():
    cfg = {"img_size": 28, "patch_size": 7, "embed_dim": 32, "enc_depth": 1, "enc_heads": 4}
    # Checkpoints from before --encoder existed have no key and are ViT models.
    assert isinstance(build_encoder(cfg), ViTEncoder)
    assert isinstance(build_encoder({**cfg, "encoder": "vit"}), ViTEncoder)
    with pytest.raises(ValueError, match="Unknown encoder"):
        build_encoder({**cfg, "encoder": "missing"})
    # An unknown name points to the module flag the checkpoint recorded in training.
    with pytest.raises(ValueError, match="trained with --encoder-module my_pkg.enc; pass the same flag"):
        build_encoder({**cfg, "encoder": "missing", "encoder_module": ["my_pkg.enc"]})
    with pytest.raises(ValueError, match="patch_size"):
        build_encoder({"encoder": "vit", "img_size": 28})
    with pytest.raises(ValueError, match="already registered"):
        register_encoder("vit", lambda _: None)

    class Registered(ViTEncoder):
        pass

    register_encoder("registered-test", lambda c: Registered(
        img_size=int(c["img_size"]), patch_size=int(c["patch_size"]), embed_dim=int(c["embed_dim"]),
        depth=int(c["enc_depth"]), heads=int(c["enc_heads"]),
    ))
    try:
        assert isinstance(build_encoder({**cfg, "encoder": "registered-test"}), Registered)
    finally:
        ENCODERS.pop("registered-test")


def test_rep_relu_keeps_exact_zeros_and_gelu_gradient():
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], requires_grad=True)
    y = rep_relu(x)
    assert torch.equal(y, torch.relu(x))
    y.sum().backward()
    z = x.detach().clone().requires_grad_(True)
    torch.nn.functional.gelu(z).sum().backward()
    assert torch.allclose(x.grad, z.grad)
    with pytest.raises(ValueError, match="relu_out"):
        JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, relu_out=True, head_mode="residual")


def _legacy_adaln_forward(blk, x, cond, attn_mask=None, is_causal=False, tokens_per_frame=1):
    """The original AdaLNBlock.forward, which repeated the per-frame modulation over the tokens."""
    import torch.nn.functional as F

    B, L, _ = x.shape
    ada_out = blk.ada(cond)
    if tokens_per_frame > 1:
        ada_out = ada_out.repeat_interleave(tokens_per_frame, dim=1)
    sm, cm, gm, sf, cf, gf = ada_out.chunk(6, dim=-1)
    h = blk.attn_norm(blk.norm1(x) * (1.0 + cm) + sm)
    q, k, v = (t.reshape(B, L, blk.heads, blk.dim_head).transpose(1, 2) for t in blk.to_qkv(h).chunk(3, dim=-1))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
    x = x + gm * blk.to_out(out.transpose(1, 2).reshape(B, L, -1))
    return x + gf * blk.mlp(blk.norm2(x) * (1.0 + cf) + sf)


@pytest.mark.parametrize("topology", ["joint", "causal_frames", "spatial"])
def test_adaln_block_broadcast_matches_repeated_modulation(topology):
    from cleanjepa.models.predictor import AdaLNBlock

    torch.manual_seed(0)
    B, T, N, D = 2, 3, 4, 16
    blk = AdaLNBlock(D, heads=2, dim_head=8, mlp_dim=32).eval()
    torch.nn.init.normal_(blk.ada[-1].weight, std=0.5)  # Zero-initialized: would hide the modulation.
    torch.nn.init.normal_(blk.ada[-1].bias, std=0.5)
    frame_ids = torch.arange(T).repeat_interleave(N)
    cases = {  # Every way TokenPredictor and ARPredictor call the block: (x, cond, kwargs).
        "joint": ((B, T * N, D), (B, T, D), {"attn_mask": frame_ids[:, None] >= frame_ids[None], "tokens_per_frame": N}),
        "causal_frames": ((B, T, D), (B, T, D), {"is_causal": True}),
        "spatial": ((B * T, N, D), (B * T, 1, D), {"tokens_per_frame": N}),
    }
    x_shape, cond_shape, kwargs = cases[topology]
    x = torch.randn(x_shape, requires_grad=True)
    cond = torch.randn(cond_shape, requires_grad=True)

    got = blk(x, cond, **kwargs)
    expected = _legacy_adaln_forward(blk, x, cond, **kwargs)
    assert torch.equal(got, expected)  # Same elementwise ops on the same values.
    # Backward sums the broadcast gradient in a different order than repeat_interleave did.
    weights = torch.randn_like(got)
    grads = torch.autograd.grad((got * weights).sum(), (x, cond, blk.ada[-1].weight))
    expected_grads = torch.autograd.grad((expected * weights).sum(), (x, cond, blk.ada[-1].weight))
    for g, e in zip(grads, expected_grads, strict=True):
        assert torch.allclose(g, e, rtol=1e-5, atol=1e-6)


def test_vit_without_cls_token():
    enc = ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4, use_cls_token=False)
    assert enc.cls_token is None and enc.pos_embed.shape == (1, 16, 32)
    x = torch.randn(2, 3, 28, 28)
    assert enc(x, return_tokens="patches").shape == (2, 16, 32)
    assert enc(x, mask_indices=torch.arange(5)[None].expand(2, -1), return_tokens="all").shape == (2, 5, 32)
    with pytest.raises(ValueError, match="use_cls_token"):
        enc(x, return_tokens="cls")


def test_projector_activation_and_legacy_checkpoints(monkeypatch, tmp_path):
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, **TINY_MODEL)
    assert isinstance(model.projector.net[2], torch.nn.GELU)
    _train(monkeypatch, _load_recipe("train_wm"), *_toy_args(tmp_path), "--epochs", "1", "--save-dir", str(tmp_path))
    path = tmp_path / "epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    assert ckpt["args"]["projector_act"] == "gelu"
    del ckpt["args"]["projector_act"]  # Saved before the flag existed: those models used SiLU.
    torch.save(ckpt, path)
    loaded, _, _ = load_world_model(str(path), torch.device("cpu"))
    assert isinstance(loaded.projector.net[2], torch.nn.SiLU)


class _LegacyMaskedPatchPredictor(torch.nn.Module):
    """Verbatim copy of the predictor that recipes/train_ijepa.py and train_vjepa.py defined."""

    def __init__(self, num_patches, enc_dim, pred_dim=192, depth=4, heads=3):
        super().__init__()
        self.in_proj = torch.nn.Linear(enc_dim, pred_dim)
        self.mask_token = torch.nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pos_embed = torch.nn.Parameter(torch.zeros(1, num_patches, pred_dim))
        self.blocks = torch.nn.ModuleList([TransformerBlock(pred_dim, heads) for _ in range(depth)])
        self.norm = torch.nn.LayerNorm(pred_dim)
        self.out_proj = torch.nn.Linear(pred_dim, enc_dim)
        torch.nn.init.trunc_normal_(self.mask_token, std=0.02)
        torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, ctx_tokens, ctx_idx, tgt_idx):
        B, M_ctx, _ = ctx_tokens.shape
        D_p = self.pos_embed.size(-1)
        pos = self.pos_embed.expand(B, -1, -1)
        ctx_pos = torch.gather(pos, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, D_p))
        tgt_pos = torch.gather(pos, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, D_p))
        x = torch.cat([self.in_proj(ctx_tokens) + ctx_pos, self.mask_token + tgt_pos], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.out_proj(self.norm(x[:, M_ctx:]))


def test_masked_predictor_loads_legacy_recipe_checkpoints():
    torch.manual_seed(0)
    legacy = _LegacyMaskedPatchPredictor(16, 32, pred_dim=24, depth=2, heads=3)
    # Perturb every parameter so a default-initialized new module cannot pass by coincidence.
    with torch.no_grad():
        for p in legacy.parameters():
            p.add_(0.1 * torch.randn_like(p))
    new = MaskedPredictor(16, 32, pred_dim=24, depth=2, heads=3)
    assert list(new.state_dict()) == list(legacy.state_dict())
    new.load_state_dict(legacy.state_dict())  # strict: no missing or unexpected keys.

    gen = torch.Generator().manual_seed(1)
    order = torch.stack([torch.randperm(16, generator=gen) for _ in range(3)])  # (B, N)
    ctx_idx, tgt_idx = order[:, :10].sort(dim=1).values, order[:, 10:]
    ctx = torch.randn(3, 10, 32, generator=gen)
    assert torch.equal(new(ctx, ctx_idx, tgt_idx), legacy(ctx, ctx_idx, tgt_idx))


def test_masked_predictor_mask_groups_use_their_own_token():
    torch.manual_seed(0)
    pred = MaskedPredictor(num_tokens=12, enc_dim=16, pred_dim=24, depth=2, heads=3,
                           num_mask_tokens=2).eval()
    gen = torch.Generator().manual_seed(0)
    ctx = torch.randn(2, 5, 16, generator=gen)
    ctx_idx = torch.tensor([[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]])
    tgt_idx = torch.tensor([[1, 3, 11], [0, 10, 2]])
    with torch.no_grad():
        out0 = pred(ctx, ctx_idx, tgt_idx, mask_group=0)
        out1 = pred(ctx, ctx_idx, tgt_idx, mask_group=1)
        assert not torch.allclose(out0, out1, atol=1e-5)
        pred.mask_token[1].add_(torch.arange(pred.mask_token.size(-1)).float() * 0.1)
        assert torch.equal(pred(ctx, ctx_idx, tgt_idx, mask_group=0), out0)
        assert not torch.allclose(pred(ctx, ctx_idx, tgt_idx, mask_group=1), out1, atol=1e-5)
    with pytest.raises(ValueError, match="mask_group"):
        pred(ctx, ctx_idx, tgt_idx, mask_group=2)


def test_masked_predictor_expands_legacy_single_mask_token():
    torch.manual_seed(0)
    legacy = _LegacyMaskedPatchPredictor(16, 32, pred_dim=24, depth=2, heads=3).eval()
    with torch.no_grad():
        for p in legacy.parameters():
            p.add_(0.1 * torch.randn_like(p))
    new = MaskedPredictor(16, 32, pred_dim=24, depth=2, heads=3,
                          num_mask_tokens=2, zero_init_mask_tokens=True).eval()
    assert not new.mask_token.any()
    new.load_state_dict(legacy.state_dict())
    assert torch.equal(new.mask_token[0], legacy.mask_token[0])
    assert torch.equal(new.mask_token[1], legacy.mask_token[0])
    gen = torch.Generator().manual_seed(1)
    ctx = torch.randn(3, 10, 32, generator=gen)
    ctx_idx = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]] * 3)
    tgt_idx = torch.tensor([[10, 12, 15]] * 3)
    for group in (0, 1):
        assert torch.equal(new(ctx, ctx_idx, tgt_idx, mask_group=group), legacy(ctx, ctx_idx, tgt_idx))


def test_masked_predictor_shapes_and_permutation_equivariance():
    torch.manual_seed(0)
    pred = MaskedPredictor(num_tokens=12, enc_dim=16, pred_dim=24, depth=2, heads=3).eval()
    gen = torch.Generator().manual_seed(0)
    ctx = torch.randn(2, 5, 16, generator=gen)
    ctx_idx = torch.tensor([[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]])
    tgt_idx = torch.tensor([[1, 3, 11], [0, 10, 2]])
    out = pred(ctx, ctx_idx, tgt_idx)
    assert out.shape == (2, 3, 16)
    # Positions come only from the indices, so shuffling the context (tokens and indices together)
    # leaves the predictions unchanged, and shuffling the targets permutes them the same way.
    c_perm, t_perm = torch.tensor([4, 0, 3, 1, 2]), torch.tensor([2, 0, 1])
    shuffled = pred(ctx[:, c_perm], ctx_idx[:, c_perm], tgt_idx[:, t_perm])
    assert torch.allclose(shuffled, out[:, t_perm], atol=1e-5)
    # Predictions depend on the target positions: other positions give other outputs.
    moved = pred(ctx, ctx_idx, tgt_idx.flip(0))
    assert not torch.allclose(moved, out, atol=1e-3)


def test_masked_predictor_matches_official_ijepa_predictor():
    # Reference output of the official I-JEPA VisionTransformerPredictor (facebookresearch/ijepa at
    # commit 52c1ae9) loaded with these weights, with LayerNorm eps 1e-5 to match CleanJepa: context
    # tokens plus position embeddings, then one mask token plus position embedding per target, and
    # the outputs at the target positions.
    pred = MaskedPredictor(num_tokens=16, enc_dim=8, pred_dim=12, depth=2, heads=2).eval()
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _, p in sorted(pred.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
    ctx = torch.randn(2, 5, 8, generator=gen)
    ctx_idx = torch.tensor([[0, 2, 5, 7, 9], [1, 4, 6, 11, 14]])
    tgt_idx = torch.tensor([[3, 10, 15], [0, 8, 13]])
    official = torch.tensor([
        [[2.802828, 0.483837, 2.040395, 1.225021, -0.869766, 1.036001, 1.190682, 1.685399],
         [2.809998, 0.472203, 2.048809, 1.167480, -0.815089, 0.993210, 1.267955, 1.678594],
         [2.813848, 0.458687, 1.963652, 1.411798, -0.765822, 0.952002, 1.180723, 1.562906]],
        [[2.853040, 0.338464, 1.949975, 1.221966, -0.643758, 0.957019, 1.264275, 1.584045],
         [2.818364, 0.400789, 1.960948, 1.204033, -0.770029, 1.009958, 1.231274, 1.643155],
         [2.781004, 0.411343, 1.874183, 1.182459, -0.818327, 1.112031, 1.100572, 1.616171]],
    ])  # fmt: skip
    with torch.no_grad():
        assert torch.allclose(pred(ctx, ctx_idx, tgt_idx), official, atol=1e-5)


def test_ar_predictor_matches_official_lewm_predictor():
    # Reference output of the official LeWM ARPredictor (lucas-maes/le-wm at commit 8edfeb3,
    # module.py) loaded with these weights. LeWM's config sets input_dim = hidden_dim = output_dim
    # = embed_dim, so its input, condition, and output projections are identities; the official
    # pos_embedding, attention norm, qkv, output projection, MLP, AdaLN modulation, and final norm
    # map one to one onto frame_pos, attn_norm, to_qkv, to_out, mlp, ada, and norm.
    pred = ARPredictor(num_frames=3, embed_dim=8, depth=2, heads=2, dim_head=4, mlp_dim=16).eval()
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _, p in sorted(pred.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
    x = torch.randn(2, 3, 8, generator=gen)  # (B, T, D) frame embeddings
    cond = torch.randn(2, 3, 8, generator=gen)  # (B, T, D) action embeddings
    official = torch.tensor([
        [[0.759808, 0.634248, -0.928652, -0.628975, 0.543996, 0.119544, -0.075593, -0.095325],
         [-0.344688, -0.368524, -0.414726, -0.637480, 0.781203, -0.358073, -0.164399, -0.345097],
         [-0.260371, 0.142327, -0.358965, -0.522300, 0.982198, -0.294752, 0.051855, -0.099894]],
        [[-0.544326, 0.945490, -0.345930, -0.451992, 0.597613, -0.343046, -0.250638, -0.141921],
         [2.752300, 0.215275, -0.184629, -0.766986, 0.073072, -0.431623, 0.371011, -0.045410],
         [1.478869, 0.015940, -0.196025, -0.630185, 0.833546, -0.490458, -0.786470, -0.238815]],
    ])  # fmt: skip
    with torch.no_grad():
        assert torch.allclose(pred(x, cond), official, atol=1e-5)


def test_block_causal_mask_known_answer():
    mask = block_causal_mask(num_frames=3, tokens_per_frame=2)
    frame = torch.tensor([0, 0, 1, 1, 2, 2])
    expected = torch.tensor([[int(frame[j] <= frame[i]) for j in range(6)] for i in range(6)]).bool()
    assert torch.equal(mask, expected)
    # Hand-written rows: frame 0 sees only itself, frame 1 sees frames 0-1, frame 2 sees everything.
    assert mask[0].tolist() == [True, True, False, False, False, False]
    assert mask[3].tolist() == [True, True, True, True, False, False]
    assert mask[5].all()


def test_rope_rotate_known_answer():
    # d = 2: one pair rotated by the angle pos (frequency 10000^0 = 1).
    x = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    out = rope_rotate(x, torch.tensor([0.0, math.pi / 2, math.pi]))
    assert torch.allclose(out, torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, -2.0]]), atol=1e-6)
    # Scores between rotated queries and keys depend only on the position difference.
    gen = torch.Generator().manual_seed(0)
    q, k = torch.randn(1, 8, generator=gen), torch.randn(1, 8, generator=gen)

    def score(m, n):
        return (rope_rotate(q, torch.tensor([m])) * rope_rotate(k, torch.tensor([n]))).sum()

    assert torch.allclose(score(5.0, 2.0), score(13.0, 10.0), atol=1e-5)
    assert not torch.allclose(score(5.0, 2.0), score(5.0, 4.0), atol=1e-3)


def _fill_ac_weights(model):
    """Deterministic weights, independent of torch's version-specific module initialization."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            values = torch.linspace(-0.2, 0.2, p.numel()).reshape(p.shape)
            if p.ndim == 1:
                p.copy_(1.0 + values if name.endswith("weight") else values)
            else:
                p.copy_(values)
        for b in model.buffers():
            b.zero_()


def test_ac_predictor_matches_official_vjepa2_ac_predictor():
    """Reference output of facebookresearch/vjepa2 @ 204698b (VisionTransformerPredictorAC).

    The official weight layout is copied into ACPredictor (same Linear/LayerNorm/MLP names), and its
    RoPE is patched to `rope_rotate`, as the issue permits: the official code block-repeats the
    frequencies, while CleanJepa gives each pair one frequency. Weights and inputs are deterministic
    (no module-init RNG), so the reference is stable across torch versions. A 1e-4 absolute tolerance
    covers the official action/frame qkv split and CPU SDPA reduction order; the same attention path
    without RoPE matches to ~2e-7.
    """
    pred = ACPredictor(embed_dim=4, action_dim=2, grid_size=(2, 2), state_dim=2, pred_dim=12, depth=1, heads=2).eval()
    _fill_ac_weights(pred)
    z = torch.linspace(-1.0, 1.0, 32).reshape(1, 2, 4, 4)
    act = torch.linspace(-0.5, 0.5, 4).reshape(1, 2, 2)
    states = torch.linspace(0.2, 0.8, 4).reshape(1, 2, 2)
    official = torch.tensor([
        -0.03395817, 0.25321093, 0.54038012, 0.82754928, -0.03395678, 0.25321403,
        0.54038489, 0.82755572, -0.03395614, 0.25321558, 0.54038727, 0.82755893,
        -0.03395574, 0.25321642, 0.54038852, 0.82756060, -0.03395520, 0.25321746,
        0.54039019, 0.82756287, -0.03395508, 0.25321773, 0.54039055, 0.82756335,
        -0.03395514, 0.25321782, 0.54039085, 0.82756370, -0.03395507, 0.25321794,
        0.54039103, 0.82756406,
    ]).reshape(1, 2, 4, 4)  # fmt: skip
    with torch.no_grad():
        out = pred(z, act, states)
    torch.testing.assert_close(out, official, rtol=0, atol=1e-4)


def _tiny_ac_predictor(**kwargs):
    torch.manual_seed(0)
    return ACPredictor(embed_dim=8, action_dim=2, grid_size=(2, 3), pred_dim=24, depth=2, heads=2, **kwargs).eval()


def test_ac_predictor_shapes_and_frame_causality():
    pred = _tiny_ac_predictor()
    gen = torch.Generator().manual_seed(0)
    z, act = torch.randn(2, 4, 6, 8, generator=gen), torch.randn(2, 4, 2, generator=gen)
    out = pred(z, act)
    assert out.shape == (2, 4, 6, 8)
    # Changing frame 2 (its tokens or its action) leaves the predictions of frames 0-1 unchanged.
    z2, act2 = z.clone(), act.clone()
    z2[:, 2] += 1.0
    act2[:, 2] += 1.0
    out2 = pred(z2, act2)
    assert torch.allclose(out2[:, :2], out[:, :2], atol=1e-6)
    assert not torch.allclose(out2[:, 2:], out[:, 2:], atol=1e-3)
    # The action of frame t conditions the prediction made at frame t (of frame t + 1).
    act3 = act.clone()
    act3[:, 1] += 1.0
    out3 = pred(z, act3)
    assert torch.allclose(out3[:, :1], out[:, :1], atol=1e-6)
    assert not torch.allclose(out3[:, 1], out[:, 1], atol=1e-3)
    # A shorter clip gives the same predictions as the prefix of a longer one.
    assert torch.allclose(pred(z[:, :2], act[:, :2]), out[:, :2], atol=1e-5)


def test_ac_predictor_state_tokens():
    pred = _tiny_ac_predictor(state_dim=3)
    z, act, states = torch.randn(1, 3, 6, 8), torch.randn(1, 3, 2), torch.randn(1, 3, 3)
    out = pred(z, act, states)
    assert out.shape == (1, 3, 6, 8)
    later = states.clone()
    later[:, 2] += 1.0
    assert torch.allclose(pred(z, act, later)[:, :2], out[:, :2], atol=1e-6)
    with pytest.raises(ValueError, match="states"):
        pred(z, act)
    with pytest.raises(ValueError, match="state_dim=0"):
        VJEPA2ACWorldModel(_tiny_encoder(), pred, history_size=2)


@pytest.mark.parametrize("video", [False, True])
def test_vjepa2_ac_world_model_freezes_encoder_and_plans(video):
    torch.manual_seed(0)
    if video:
        encoder = VideoViTEncoder(num_frames=2, img_size=28, patch_size=7, tubelet_size=2, embed_dim=32, depth=1, heads=4)
        grid = (encoder.h_grid, encoder.w_grid)
    else:
        encoder, grid = _tiny_encoder(), 4
    predictor = ACPredictor(32, action_dim=2, grid_size=grid, pred_dim=24, depth=1, heads=2)
    model = VJEPA2ACWorldModel(encoder, predictor, history_size=2).train()
    assert not encoder.training and not any(p.requires_grad for p in encoder.parameters())
    assert all(p.requires_grad for p in predictor.parameters())

    pixels = torch.randn(2, 3, 3, 28, 28)
    emb = model.encode_pixels(pixels)
    assert emb.shape == (2, 3, 16, 32)
    # Layer-normed tokens: zero mean and unit (biased) variance over D.
    assert torch.allclose(emb.mean(-1), torch.zeros(2, 3, 16), atol=1e-5)
    assert torch.allclose(emb.var(-1, unbiased=False), torch.ones(2, 3, 16), atol=1e-3)
    assert model.predict(emb, torch.randn(2, 3, 2)).shape == (2, 3, 16, 32)
    assert model.rollout(emb[:, :1], torch.randn(2, 4, 2)).shape == (2, 5, 16, 32)

    # L1 goal energy on the last step: mean |pred - goal| over tokens and channels.
    pred_emb, goal = torch.zeros(1, 2, 3, 16, 32), torch.zeros(1, 1, 16, 32)
    pred_emb[0, 1, -1] = 2.0
    pred_emb[0, 0, 0] = 5.0  # Earlier steps do not count.
    assert torch.allclose(model.goal_cost(pred_emb, goal), torch.tensor([[0.0, 2.0]]))

    for name in ("cem", "mppi", "grad"):
        plan = build_planner(name, model, horizon=2, num_samples=8, n_steps=2).plan(pixels[:, :2], pixels[:, 2:], action_dim=2)
        assert plan.shape == (2, 2, 2)
    assert model.training and not encoder.training  # Planning restores the modes.


# -- LeWAM --


class _IdentityEncoder(torch.nn.Module):
    """Stands in for the image encoder: the tests feed latents-sized inputs straight to the MoT."""

    embed_dim = 8

    def forward(self, x):
        return x


def _lewam(fs=2, K=4, Q=1, H=2, goal="sampled", action_head="flow", state_head="mse", **kwargs):
    from cleanjepa import LeWAM

    cfg = {"z_dim": 8, "proj_hidden": 16, "d_model": 16, "n_heads": 2, "depth": 2, "dropout": 0.0, "n_flow_steps": 4,
           "flow_alpha_state": 1.5, **kwargs}  # fmt: skip
    return LeWAM(_IdentityEncoder(), 3, frameskip=fs, num_actions_pred=K, num_states_pred=Q, history_len=H,
                 goal_type=goal, action_head=action_head, state_head=state_head, **cfg).eval()  # fmt: skip


def _fill_by_name(model):
    """Deterministic MoT parameters from each parameter's name (encoder and projector untouched)."""
    import zlib

    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith(("encoder.", "projector.")):
                continue
            phase = zlib.crc32(name.encode()) % 1000
            p.copy_((0.1 * torch.sin(torch.arange(p.numel(), dtype=torch.float64) * 0.7 + phase)).reshape(p.shape))


def _lewam_inputs(B=4, H=2, K=4, z=8, A=3):
    def wave(*shape):
        return torch.sin(torch.arange(math.prod(shape), dtype=torch.float32) * 0.31).reshape(shape)

    pad = torch.zeros(B, H, dtype=torch.bool)
    pad[0, 0] = True
    return wave(B, H, z), pad, wave(B, K, A) * 2, wave(B, z) * 1.5 + 0.1, torch.linspace(0.1, 1.0, B)


def test_lewam_attention_map_is_the_papers():
    """Hand-written mask for H=2, Q=1, frameskip=2, K=3 with a goal token (tokens 0-1 history, 2 state slot,
    3 goal, 4-5 clean actions, 6-8 action slots), and the state slots' causal order for Q=2."""
    rows = {
        0: [0, 1], 1: [0, 1],
        2: [0, 1, 2, 4, 5],  # state slot: history, itself, both clean actions of its chunk
        3: [0, 1, 3],  # goal: history and itself
        4: [0, 1, 4], 5: [0, 1, 4, 5],  # clean actions: history and causal
        6: [0, 1, 3, 6], 7: [0, 1, 3, 6, 7], 8: [0, 1, 3, 6, 7, 8],  # action slots: history, goal, causal
    }  # fmt: skip
    expected = torch.zeros(9, 9, dtype=torch.bool)
    for row, cols in rows.items():
        expected[row, cols] = True
    assert torch.equal(_lewam(fs=2, K=3, Q=1).attends, expected)

    attends = _lewam(fs=1, K=2, Q=2, goal="none").attends  # 0-1 history, 2-3 slots, 4-5 clean, 6-7 action slots
    assert attends[2].nonzero().flatten().tolist() == [0, 1, 2, 4]
    assert attends[3].nonzero().flatten().tolist() == [0, 1, 2, 3, 4, 5]


def test_lewam_matches_official_outputs():
    """Outputs of the official LeWAM (github.com/MinghaoFu/lewam @ 85f014f) on the same parameters and inputs.

    The official module loads this module's state_dict unchanged (only the encoder differs); its
    forward_mot, predict_actions, and predict_states then match these values.
    """
    model = _lewam()
    _fill_by_name(model)
    z_hist, pad, actions, z_goal, h_norm = _lewam_inputs()
    keep = torch.tensor([True, False, True, False])
    with torch.no_grad():
        a, s = model.forward_mot(z_hist, pad, actions[:, :2], actions + 0.3, None, torch.linspace(0, 0.9, 4), None,
                                 z_goal, h_norm, keep)  # fmt: skip
        pa = model.predict_actions(z_hist, pad, z_goal=z_goal, h_norm=h_norm, action_noise=torch.cos(actions))
        ps = model.predict_states(z_hist, pad, actions)
    ref_action = [[-0.023584, 0.059740, 0.158008], [-0.012982, 0.060019, 0.147519],
                  [-0.023551, 0.059235, 0.157769], [-0.011985, 0.061707, 0.147207]]  # fmt: skip
    ref_state = [[0.147687, 0.034721, -0.062119, -0.061136], [0.149364, 0.042197, -0.060760, -0.068061],
                 [0.167091, 0.039798, -0.079461, -0.073254], [0.145300, 0.037735, -0.058508, -0.062684]]  # fmt: skip
    ref_policy = [[0.745450, 1.059799, 1.025027], [0.874239, 0.583640, 0.234312],
                  [0.106519, -0.159123, -0.238634], [-0.404154, -0.336658, -0.085454]]  # fmt: skip
    assert torch.allclose(a[:, 0], torch.tensor(ref_action), atol=2e-6)
    assert torch.allclose(s[:, 0, :4], torch.tensor(ref_state), atol=2e-6)
    assert torch.allclose(pa[:, -1], torch.tensor(ref_policy), atol=2e-6)
    assert torch.allclose(ps[:, 0, :4], torch.tensor(ref_state), atol=2e-6)  # the dynamics ignore the policy slots


def test_lewam_masks_padding_and_dropped_goals():
    """A padded history frame, a dropped goal, and the policy's inputs cannot change what they are masked from."""
    model = _lewam(state_head="flow")
    _fill_by_name(model)
    z_hist, pad, actions, z_goal, h_norm = _lewam_inputs()
    keep = torch.tensor([True, False, True, False])
    other_hist = z_hist.clone()
    other_hist[0, 0] += 5.0  # row 0's first frame is padding
    tau = torch.full((4,), 0.5)

    def run(hist, goal, h, slots, noisy_state):
        with torch.no_grad():
            return model.forward_mot(hist, pad, actions[:, :2], slots, noisy_state, tau, tau, goal, h, keep)

    zeros = actions.new_zeros(4, 1, 8)
    base_a, base_s = run(z_hist, z_goal, h_norm, actions, zeros)
    a, s = run(other_hist, z_goal, h_norm, actions, zeros)
    assert torch.allclose(a, base_a, atol=1e-6) and torch.allclose(s, base_s, atol=1e-6)  # padded frame: no effect
    a, s = run(z_hist, z_goal + 3.0, h_norm.flip(0), actions, zeros)
    assert torch.allclose(a[1::2], base_a[1::2], atol=1e-6)  # dropped goals and their horizons: no effect
    assert not torch.allclose(a[0::2], base_a[0::2])  # kept goals do matter
    assert torch.equal(s, base_s)  # the dynamics never see the goal
    a, s = run(z_hist, z_goal, h_norm, actions + 1.0, torch.ones_like(zeros))
    assert not torch.allclose(s, base_s) and not torch.allclose(a, base_a)  # each head reads its own slots
    assert torch.allclose(run(z_hist, z_goal, h_norm, actions + 1.0, zeros)[0], a, atol=1e-6)  # policy ignores state slots
    assert torch.allclose(run(z_hist, z_goal, h_norm, actions, torch.ones_like(zeros))[1], s, atol=1e-6)  # and vice versa


def test_lewam_flow_loss_known_answer(monkeypatch):
    """With a zero velocity field the flow loss is the masked mean of (target - noise)^2 over the same draws."""
    model = _lewam(state_head="flow", goal="none")
    B, K, A, z = 3, 4, 3, 8
    target = torch.randn(B, K, A, generator=torch.Generator().manual_seed(0))
    valid = torch.tensor([[1.0, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]])
    state_target = torch.randn(B, 1, z, generator=torch.Generator().manual_seed(1))
    monkeypatch.setattr(model, "forward_mot", lambda *a, **k: (torch.zeros(B, K, A), torch.zeros(B, 1, z)))

    torch.manual_seed(5)
    loss_a, loss_s = model.loss(torch.zeros(B, 2, z), torch.zeros(B, 2, dtype=torch.bool), target, valid,
                                state_target, torch.ones(B, 1))  # fmt: skip
    torch.manual_seed(5)
    torch.rand(B)  # tau_a
    action_noise = torch.randn(B, K, A)
    torch.rand(B)  # tau_s
    state_noise = torch.randn(B, 1, z)
    per_token = (target - action_noise).pow(2).mean(-1)
    # Rows average their valid actions; a row without any contributes 0.
    expected_a = (per_token[0].mean() + per_token[1, :2].mean() + 0.0) / 3
    assert torch.allclose(loss_a, expected_a)
    assert torch.allclose(loss_s, (state_target - state_noise).pow(2).mean())


def test_lewam_flow_sampler_integrates_the_velocity(monkeypatch):
    """Euler integration of a constant velocity v over n steps from noise x0 ends at x0 + v."""
    model = _lewam(state_head="flow")
    v = torch.tensor([0.5, -1.0, 2.0])
    monkeypatch.setattr(model, "forward_mot", lambda *a, **k: (v.expand(2, 4, 3), torch.ones(2, 1, 8)))
    noise = torch.randn(2, 4, 3)
    hist, pad = torch.zeros(2, 2, 8), torch.zeros(2, 2, dtype=torch.bool)
    assert torch.allclose(model.predict_actions(hist, pad, action_noise=noise), noise + v)
    state_noise = torch.randn(2, 1, 8)
    assert torch.allclose(model.predict_states(hist, pad, torch.zeros(2, 2, 3), state_noise=state_noise), state_noise + 1)


def test_lewam_rollout_slides_predicted_latents_into_the_history():
    """rollout() equals predicting one latent per model step and sliding it in; the past actions are ignored."""
    model = _lewam(fs=2, K=4, H=2)
    _fill_by_name(model)
    init = torch.randn(2, 2, 8)
    plan = torch.randn(2, 3, 6)  # 1 past transition + 2 model steps of frameskip * A
    out = model.rollout(init, plan)
    assert out.shape == (2, 4, 8) and torch.equal(out[:, :2], init)
    pad = torch.zeros(2, 2, dtype=torch.bool)
    with torch.no_grad():
        first = model.predict_states(init, pad, plan[:, 1].reshape(2, 2, 3))
        second = model.predict_states(torch.cat([init[:, 1:], first], 1), pad, plan[:, 2].reshape(2, 2, 3))
    assert torch.allclose(out[:, 2:], torch.cat([first, second], 1))
    other = plan.clone()
    other[:, 0] += 7.0
    assert torch.equal(model.rollout(init, other), out)
    goal = torch.zeros(2, 1, 8)
    assert torch.allclose(model.goal_cost(out[:, None], goal), out[:, None, -1].pow(2).mean(-1))


# --- INTACT -----------------------------------------------------------------------------------
# Official INTACT code (github.com/zju3dv/INTACT-JEPA at commit f090746; MIT License, Copyright (c)
# 2026 the INTACT authors): `IntentActionActor` (module.py), `JEPA.action_nll` (jepa.py), and
# `construct_intents` and `paired_intent_action_loss` (train.py), transcribed with the config object
# replaced by the two weights.


class _OfficialIntentActionActor(torch.nn.Module):
    def __init__(self, *, embed_dim, action_emb_dim, action_dim, hidden_dim=1024, depth=3, dropout=0.0,
                 min_log_std=-5.0, max_log_std=2.0):  # fmt: skip
        super().__init__()
        self.min_log_std, self.max_log_std, self.action_dim = min_log_std, max_log_std, action_dim
        layers = [torch.nn.Linear(3 * embed_dim + action_emb_dim, hidden_dim), torch.nn.LayerNorm(hidden_dim), torch.nn.GELU()]
        for _ in range(depth - 1):
            layers.extend([torch.nn.Dropout(dropout), torch.nn.Linear(hidden_dim, hidden_dim), torch.nn.LayerNorm(hidden_dim),
                           torch.nn.GELU()])  # fmt: skip
        layers.append(torch.nn.Linear(hidden_dim, 2 * action_dim))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, z, intent, prev_act_emb):
        params = self.net(torch.cat([z, intent, z * intent, prev_act_emb], dim=-1))
        mean, log_std = params.chunk(2, dim=-1)
        return mean, log_std.clamp(self.min_log_std, self.max_log_std)


def _official_construct_intents(embeddings, intent_mode):
    current = embeddings[:, :-1]
    successor = embeddings[:, 1:]
    local = successor - current
    goal = embeddings[:, -1:].detach().expand_as(current)
    displacement = goal - current
    if intent_mode == "waypoint":
        remaining = torch.arange(current.size(1), 0, -1, device=embeddings.device, dtype=embeddings.dtype).view(1, -1, 1)
        deployment = displacement / remaining
    else:
        deployment = displacement
    return local, deployment


class _OfficialIntactModel:
    def __init__(self, actor, action_encoder, intent_mode):
        self.intent_actor, self.action_encoder, self.intent_mode = actor, action_encoder, intent_mode

    def action_nll(self, z, intent, previous_action, target_action, reduction="mean"):
        mean, log_std = self.intent_actor(z, intent, self.action_encoder(previous_action))
        nll = 0.5 * ((target_action - mean).square() * torch.exp(-2 * log_std) + 2 * log_std).mean(dim=-1)
        return {"nll": nll, "mae": (mean - target_action).abs().mean(dim=-1)}


def _official_paired_intent_action_loss(model, embeddings, previous_actions, target_actions, local_weight, goal_weight):
    local_intent, goal_intent = _official_construct_intents(embeddings, model.intent_mode)
    current = embeddings[:, :-1]
    family_rows = [(current, local_intent, previous_actions, target_actions),
                   (current, goal_intent, previous_actions, target_actions)]  # fmt: skip
    counts = [current.numel() // current.size(-1)] * 2

    def fold(tensor):
        return tensor.reshape(-1, 1, tensor.size(-1))

    stats = model.action_nll(
        z=torch.cat([fold(row[0]) for row in family_rows], dim=0),
        intent=torch.cat([fold(row[1]) for row in family_rows], dim=0),
        previous_action=torch.cat([fold(row[2]) for row in family_rows], dim=0),
        target_action=torch.cat([fold(row[3]) for row in family_rows], dim=0),
        reduction="none",
    )
    local_nll, goal_nll = (values.mean() for values in stats["nll"].split(counts, dim=0))
    return local_weight * local_nll + goal_weight * goal_nll, local_nll, goal_nll


@pytest.mark.parametrize("mode", ["goal_displacement", "waypoint"])
def test_intact_loss_and_gradients_match_official(mode):
    from cleanjepa import IntentActionActor
    from cleanjepa.models import ActionEmbedder, intent_action_loss

    torch.manual_seed(0)
    ours = IntentActionActor(16, 16, 4, hidden_dim=32, depth=3)
    official = _OfficialIntentActionActor(embed_dim=16, action_emb_dim=16, action_dim=4, hidden_dim=32, depth=3)
    official.load_state_dict(ours.state_dict())  # Same layers, same keys.
    encoder = ActionEmbedder(4, 16)
    emb = torch.randn(5, 4, 16)
    prev, act = torch.randn(5, 3, 4), torch.randn(5, 3, 4)

    emb_ours = emb.clone().requires_grad_(True)
    loss, stats = intent_action_loss(ours, encoder, emb_ours, prev, act, 0.1, 0.05, mode)
    loss.backward()
    actor_grads = [p.grad.clone() for p in ours.parameters()]
    encoder_grads = [p.grad.clone() for p in encoder.parameters()]
    encoder.zero_grad()

    emb_off = emb.clone().requires_grad_(True)
    ref, local_nll, goal_nll = _official_paired_intent_action_loss(
        _OfficialIntactModel(official, encoder, mode), emb_off, prev, act, 0.1, 0.05
    )
    ref.backward()
    assert loss.item() == pytest.approx(ref.item(), rel=1e-6)
    assert stats["intact_local_nll"].item() == pytest.approx(local_nll.item(), rel=1e-6)
    assert stats["intact_goal_nll"].item() == pytest.approx(goal_nll.item(), rel=1e-6)
    torch.testing.assert_close(emb_ours.grad, emb_off.grad)  # The local intent trains the encoder.
    for a, b in zip(actor_grads, official.parameters(), strict=True):
        torch.testing.assert_close(a, b.grad)
    for a, b in zip(encoder_grads, encoder.parameters(), strict=True):
        torch.testing.assert_close(a, b.grad)


def test_intact_intents_and_nll_known_values():
    from cleanjepa.models.intact import construct_intents, gaussian_action_nll

    # Latents 0, 1, 3, 6 on one axis: local intents 1, 2, 3; goal displacements 6, 5, 3, and
    # waypoints 6 / 3, 5 / 2, 3 / 1.
    emb = torch.tensor([0.0, 1.0, 3.0, 6.0]).view(1, 4, 1)
    local, goal = construct_intents(emb, "goal_displacement")
    assert local.flatten().tolist() == [1.0, 2.0, 3.0] and goal.flatten().tolist() == [6.0, 5.0, 3.0]
    assert construct_intents(emb, "waypoint")[1].flatten().tolist() == [2.0, 2.5, 3.0]
    # NLL = 0.5 * ((a - mu)^2 / sigma^2 + 2 log sigma): a - mu = 2, sigma = e -> 0.5 * (4 / e^2 + 2).
    nll = gaussian_action_nll(torch.zeros(1, 1), torch.ones(1, 1), torch.full((1, 1), 2.0))
    assert nll.item() == pytest.approx(0.5 * (4 * math.exp(-2) + 2))


def test_split_projector_concatenates_two_independent_heads():
    from cleanjepa.models import MLPProjector, SplitProjector

    torch.manual_seed(0)
    proj = SplitProjector(8, 3, 5, hidden_dim=16).eval()
    x = torch.randn(4, 2, 8)
    out = proj(x)
    assert out.shape == (4, 2, 8)
    assert torch.equal(out[..., :3], proj.invariant_head(x)) and torch.equal(out[..., 3:], proj.variant_head(x))
    assert isinstance(proj.invariant_head, MLPProjector) and isinstance(proj.variant_head, MLPProjector)
    # The world model's embedding is [z_H, z_L]; invalid splits are refused.
    with pytest.raises(ValueError):
        JEPAWorldModel(ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4), 2, embed_dim=32, split_invariant=32)
    model = JEPAWorldModel(
        ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4), 2, embed_dim=32, split_invariant=12, **TINY_MODEL
    )
    assert isinstance(model.projector, SplitProjector) and model.projector.invariant_dim == 12


# --- Official I-JEPA / V-JEPA parity (#31, #32) -----------------------------------------------


def test_sincos_2d_pos_embed_analytical_and_vit_buffer():
    from cleanjepa.models.vit import sincos_pos_embed_1d, sincos_pos_embed_2d

    # Known-answer 1D check: embed_dim=4 -> omega = [1.0, 0.01].
    emb1 = sincos_pos_embed_1d(4, torch.tensor([0.0, 2.0]))
    expected1 = torch.tensor(
        [
            [0.0, 0.0, 1.0, 1.0],
            [math.sin(2.0), math.sin(0.02), math.cos(2.0), math.cos(0.02)],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(emb1, expected1, atol=1e-6)

    # Known-answer 2D check on a non-square 2x3 grid with D=8 (D/2=4 per axis: omega=[1.0, 0.01]).
    # Official MAE / I-JEPA encodes column x (c) in channels [0:4] and row y (r) in [4:8].
    emb2 = sincos_pos_embed_2d(8, (2, 3))
    assert emb2.shape == (6, 8)
    for r in range(2):
        for c in range(3):
            expected = torch.tensor(
                [
                    math.sin(c), math.sin(c * 0.01), math.cos(c), math.cos(c * 0.01),
                    math.sin(r), math.sin(r * 0.01), math.cos(r), math.cos(r * 0.01),
                ],
                dtype=torch.float32,
            )
            assert torch.allclose(emb2[r * 3 + c], expected, atol=1e-6)
    # Every coordinate has a distinct embedding.
    assert torch.cdist(emb2, emb2).fill_diagonal_(1.0).min().item() > 0.1

    emb2_cls = sincos_pos_embed_2d(8, (2, 3), cls_token=True)
    assert emb2_cls.shape == (7, 8)
    assert torch.equal(emb2_cls[0], torch.zeros(8))
    assert torch.equal(emb2_cls[1:], emb2)

    # ViTEncoder with pos_embed_type="sincos" registers pos_embed as a persistent buffer.
    enc = ViTEncoder(
        img_size=28, patch_size=7, embed_dim=32, depth=2, heads=4,
        use_cls_token=False, pos_embed_type="sincos", norm_eps=1e-6,
    )
    assert "pos_embed" in dict(enc.named_buffers())
    assert "pos_embed" not in dict(enc.named_parameters())
    assert "pos_embed" in enc.state_dict()
    assert not enc.pos_embed.requires_grad
    assert torch.equal(enc.pos_embed, sincos_pos_embed_2d(32, 4, cls_token=False).unsqueeze(0))

    pos_before = enc.pos_embed.clone()
    out = enc(torch.randn(2, 3, 28, 28), return_tokens="patches")
    assert out.shape == (2, 16, 32)
    out.sum().backward()
    assert enc.pos_embed.grad is None and torch.equal(enc.pos_embed, pos_before)

    # With CLS token enabled, slot 0 is the exact zero vector.
    enc_cls = ViTEncoder(
        img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4,
        use_cls_token=True, pos_embed_type="sincos",
    )
    assert enc_cls.pos_embed.shape == (1, 17, 32)
    assert torch.equal(enc_cls.pos_embed[0, 0], torch.zeros(32))
    assert enc_cls(torch.randn(2, 3, 28, 28), return_tokens="cls").shape == (2, 32)

    with pytest.raises(ValueError, match="pos_embed_type"):
        ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4, pos_embed_type="rope")


def test_sincos_3d_pos_embed_analytical_and_video_vit_buffer():
    from cleanjepa.models.video_vit import sincos_pos_embed_3d

    # Known-answer 3D check on (T=2, H=2, W=3) with D=16 (t: 8 dims, h: 4 dims, w: 4 dims).
    emb3 = sincos_pos_embed_3d(16, (2, 2, 3), uniform_power=False)
    assert emb3.shape == (12, 16)
    omega_t = [10000.0 ** (-i / 4.0) for i in range(4)]
    omega_hw = [1.0, 0.01]
    for t in range(2):
        for h in range(2):
            for w in range(3):
                expected = torch.tensor(
                    [math.sin(t * o) for o in omega_t]
                    + [math.cos(t * o) for o in omega_t]
                    + [math.sin(h * o) for o in omega_hw]
                    + [math.cos(h * o) for o in omega_hw]
                    + [math.sin(w * o) for o in omega_hw]
                    + [math.cos(w * o) for o in omega_hw],
                    dtype=torch.float32,
                )
                assert torch.allclose(emb3[t * 6 + h * 3 + w], expected, atol=1e-6)
    assert torch.cdist(emb3, emb3).fill_diagonal_(1.0).min().item() > 0.1

    # uniform_power=True splits equally: D=12 -> 4 dims per axis (t, h, w).
    emb3_u = sincos_pos_embed_3d(12, (2, 2, 2), uniform_power=True)
    assert emb3_u.shape == (8, 12)
    assert torch.cdist(emb3_u, emb3_u).fill_diagonal_(1.0).min().item() > 0.1

    vid_enc = VideoViTEncoder(
        num_frames=4, img_size=28, patch_size=7, tubelet_size=2,
        embed_dim=32, depth=2, heads=4, pos_embed_type="sincos", norm_eps=1e-6,
    )
    assert "pos_embed" in dict(vid_enc.named_buffers())
    assert "pos_embed" not in dict(vid_enc.named_parameters())
    assert "pos_embed" in vid_enc.state_dict()
    assert not vid_enc.pos_embed.requires_grad
    assert torch.equal(vid_enc.pos_embed, sincos_pos_embed_3d(32, (2, 4, 4)).unsqueeze(0))
    assert vid_enc(torch.randn(2, 3, 4, 28, 28)).shape == (2, 32, 32)

    # MaskedPredictor supports both 2D and 3D sin-cos buffers.
    pred2d = MaskedPredictor(16, enc_dim=32, pred_dim=24, depth=1, heads=3, pos_embed_type="sincos")
    assert "pos_embed" in dict(pred2d.named_buffers())
    assert not pred2d.pos_embed.requires_grad
    pred3d = MaskedPredictor(
        12, enc_dim=32, pred_dim=16, depth=1, heads=2, pos_embed_type="sincos", grid_size=(2, 2, 3),
    )
    assert torch.equal(pred3d.pos_embed, emb3.unsqueeze(0))
    with pytest.raises(ValueError, match="grid_size"):
        MaskedPredictor(12, enc_dim=32, pred_dim=16, depth=1, heads=2, pos_embed_type="sincos")
    with pytest.raises(ValueError, match="grid_size"):
        MaskedPredictor(
            16, enc_dim=32, pred_dim=16, depth=1, heads=2, pos_embed_type="sincos", grid_size=5,
        )


def test_norm_eps_propagates_and_registries_forward_parity_kwargs():
    from cleanjepa.configs import EncoderConfig, PredictorConfig
    from cleanjepa.models import build_predictor

    def layer_norm_eps(module: torch.nn.Module) -> list[float]:
        return [m.eps for m in module.modules() if isinstance(m, torch.nn.LayerNorm)]

    # Default remains 1e-5 everywhere for v0.4 backward compatibility.
    vit_def = ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=2, heads=4)
    vid_def = VideoViTEncoder(
        num_frames=4, img_size=28, patch_size=7, tubelet_size=2, embed_dim=32, depth=2, heads=4
    )
    pred_def = MaskedPredictor(16, enc_dim=32, pred_dim=24, depth=2, heads=3)
    for mod in (vit_def, vid_def, pred_def):
        eps_list = layer_norm_eps(mod)
        assert len(eps_list) == 5 and all(e == 1e-5 for e in eps_list)

    # norm_eps=1e-6 propagates to every block norm and final norm.
    vit_ijepa = build_encoder(
        EncoderConfig(
            name="vit", img_size=28, patch_size=7, embed_dim=32, depth=2, heads=4,
            extra={"use_cls_token": False, "pos_embed_type": "sincos", "norm_eps": 1e-6},
        )
    )
    vid_vjepa = build_encoder(
        EncoderConfig(
            name="video_vit", num_frames=4, tubelet_size=2, img_size=28, patch_size=7,
            embed_dim=32, depth=2, heads=4,
            extra={"pos_embed_type": "sincos", "norm_eps": 1e-6, "uniform_power": True},
        )
    )
    pred_ijepa = build_predictor(
        PredictorConfig(
            name="masked", num_tokens=16, embed_dim=32, pred_dim=24, depth=2, heads=3,
            extra={"pos_embed_type": "sincos", "norm_eps": 1e-6, "independent_targets": True},
        )
    )
    assert isinstance(vit_ijepa, ViTEncoder) and not vit_ijepa.use_cls_token
    assert isinstance(vid_vjepa, VideoViTEncoder) and vid_vjepa.uniform_power
    assert isinstance(pred_ijepa, MaskedPredictor) and pred_ijepa.independent_targets
    for mod in (vit_ijepa, vid_vjepa, pred_ijepa):
        eps_list = layer_norm_eps(mod)
        assert len(eps_list) == 5 and all(e == 1e-6 for e in eps_list)
        assert "pos_embed" in dict(mod.named_buffers())


def test_masked_predictor_per_block_isolation_and_zero_cross_block_gradient():
    torch.manual_seed(0)
    pred = MaskedPredictor(num_tokens=16, enc_dim=12, pred_dim=16, depth=2, heads=2).eval()
    gen = torch.Generator().manual_seed(42)
    ctx = torch.randn(2, 4, 12, generator=gen)
    ctx_idx = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    blk_a = torch.tensor([[4, 5, 6], [4, 5, 6]])
    blk_b = torch.tensor([[10, 11, 12], [10, 11, 12]])
    blk_b_alt = torch.tensor([[13, 14, 15], [13, 14, 15]])
    blk_c_unequal = torch.tensor([[10, 11, 12, 13, 14], [10, 11, 12, 13, 14]])

    with torch.no_grad():
        ref_a = pred(ctx, ctx_idx, blk_a)
        ref_b = pred(ctx, ctx_idx, blk_b)
        ref_c = pred(ctx, ctx_idx, blk_c_unequal)

        # 1. Sequence of equal-length blocks (batched fast path) matches single-block passes.
        out_list = pred(ctx, ctx_idx, [blk_a, blk_b])
        assert len(out_list) == 2
        assert torch.allclose(out_list[0], ref_a, atol=1e-6)
        assert torch.allclose(out_list[1], ref_b, atol=1e-6)

        # 2. Sequence of unequal-length blocks matches single-block passes exactly.
        out_unequal = pred(ctx, ctx_idx, [blk_a, blk_c_unequal])
        assert torch.allclose(out_unequal[0], ref_a, atol=1e-6)
        assert torch.allclose(out_unequal[1], ref_c, atol=1e-6)

        # 3. 3D (B, K, Mb) tensor and flat 2D + num_target_blocks match single-block passes.
        tgt_3d = torch.stack([blk_a, blk_b], dim=1)  # (2, 2, 3)
        out_3d = pred(ctx, ctx_idx, tgt_3d)
        assert out_3d.shape == (2, 2, 3, 12)
        assert torch.allclose(out_3d[:, 0], ref_a, atol=1e-6)
        assert torch.allclose(out_3d[:, 1], ref_b, atol=1e-6)

        out_flat = pred(ctx, ctx_idx, torch.cat([blk_a, blk_b], dim=1), num_target_blocks=2)
        assert out_flat.shape == (2, 6, 12)
        assert torch.allclose(out_flat[:, :3], ref_a, atol=1e-6)
        assert torch.allclose(out_flat[:, 3:], ref_b, atol=1e-6)

        # 4. Forward perturbation isolation: changing block B produces ZERO change in block A.
        out_alt = pred(ctx, ctx_idx, [blk_a, blk_b_alt])
        assert torch.equal(out_alt[0], out_list[0])
        # Contrast: under joint mode (independent_targets=False), block B DOES affect block A.
        out_joint = pred(ctx, ctx_idx, [blk_a, blk_b], independent_targets=False)
        out_joint_alt = pred(ctx, ctx_idx, [blk_a, blk_b_alt], independent_targets=False)
        assert not torch.allclose(out_joint[0], out_joint_alt[0], atol=1e-5)

    # 5. Gradient isolation: loss on block A puts EXACTLY ZERO gradient on block B's pos_embed slots
    #    and produces the exact same ctx gradient as predicting block A alone.
    ctx_ref = ctx.clone().requires_grad_(True)
    pred.zero_grad(set_to_none=True)
    pred(ctx_ref, ctx_idx, blk_a).sum().backward()
    expected_ctx_grad = ctx_ref.grad.clone()

    for call in (
        lambda c: pred(c, ctx_idx, [blk_a, blk_b])[0],
        lambda c: pred(c, ctx_idx, [blk_a, blk_c_unequal])[0],
        lambda c: pred(c, ctx_idx, torch.stack([blk_a, blk_b], dim=1))[:, 0],
        lambda c: pred(c, ctx_idx, torch.cat([blk_a, blk_b], dim=1), num_target_blocks=2)[:, :3],
    ):
        ctx_in = ctx.clone().requires_grad_(True)
        pred.zero_grad(set_to_none=True)
        call(ctx_in).sum().backward()
        assert pred.pos_embed.grad is not None
        assert torch.equal(pred.pos_embed.grad[:, 10:15], torch.zeros(1, 5, 16))
        assert pred.pos_embed.grad[:, 4:7].abs().sum().item() > 0.0
        assert torch.allclose(ctx_in.grad, expected_ctx_grad, atol=1e-6)

    # The last MLP sees only targets, but both blocks still contribute to the context gradient.
    (grad_b,) = torch.autograd.grad(pred(ctx_ref, ctx_idx, blk_b).sum(), ctx_ref)
    lengths = []
    with pred.blocks[-1].mlp.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1))):
        both = pred(ctx_ref, ctx_idx, tgt_3d)
    assert lengths == [blk_a.size(1)]
    (grad_both,) = torch.autograd.grad((both[:, 0] + 2 * both[:, 1]).sum(), ctx_ref)
    torch.testing.assert_close(grad_both, expected_ctx_grad + 2 * grad_b, atol=1e-6, rtol=1e-5)

    # Sanity check: in joint mode, loss on block A DOES leak nonzero gradient into block B's slots.
    pred.zero_grad(set_to_none=True)
    pred(ctx, ctx_idx, [blk_a, blk_b], independent_targets=False)[0].sum().backward()
    assert pred.pos_embed.grad[:, 10:13].abs().sum().item() > 1e-4

    # Error handling for invalid multi-block arguments.
    pred_indep = MaskedPredictor(
        16, enc_dim=12, pred_dim=16, depth=1, heads=2, independent_targets=True
    )
    with pytest.raises(ValueError, match="num_target_blocks"):
        pred_indep(ctx, ctx_idx, blk_a)
    with pytest.raises(ValueError, match="at least one"):
        pred(ctx, ctx_idx, [])
    with pytest.raises(ValueError, match="num_target_blocks"):
        pred(ctx, ctx_idx, blk_a, num_target_blocks=2)


def test_rope_3d_analytical_and_video_vit_variable_shape():
    from cleanjepa.configs import EncoderConfig
    from cleanjepa.models.video_vit import rope_cos_sin_3d
    from cleanjepa.models.vit import apply_rope
    from cleanjepa.systems import apply_activation_checkpointing

    # Known-answer 3D RoPE check: head_dim=14 -> axis_dim=4 per axis (t, h, w), 2 trailing unrotated.
    # For theta=10000.0 and axis_dim=4, omega = [1.0, 0.01], tiled with repeat(..., 2) per axis.
    cos, sin = rope_cos_sin_3d(head_dim=14, grid_size=(2, 2, 3), theta=10000.0)
    assert cos.shape == (1, 1, 12, 12) and sin.shape == (1, 1, 12, 12)

    torch.manual_seed(0)
    q = torch.randn(2, 3, 12, 14)
    rot = apply_rope(q, cos, sin)
    assert rot.shape == q.shape
    # Position (0, 0, 0) (token 0) is the exact identity across all channels.
    assert torch.allclose(rot[:, :, 0], q[:, :, 0], atol=1e-6)
    # Trailing unrotated channels [12:14] are untouched everywhere.
    assert torch.equal(rot[..., 12:], q[..., 12:])

    # Analytical hand-computed check for token (t=1, h=1, w=2) -> flat id = 1*6 + 1*3 + 2 = 11.
    tok_q = q[0, 0, 11]
    expected = tok_q.clone()
    for axis_idx, coord in enumerate((1.0, 1.0, 2.0)):
        base = axis_idx * 4
        c0, c1 = math.cos(coord * 1.0), math.cos(coord * 0.01)
        s0, s1 = math.sin(coord * 1.0), math.sin(coord * 0.01)
        x0, x1, x2, x3 = (tok_q[base + k].item() for k in range(4))
        expected[base + 0] = x0 * c0 - x1 * s0
        expected[base + 1] = x1 * c1 + x0 * s1
        expected[base + 2] = x2 * c0 - x3 * s0
        expected[base + 3] = x3 * c1 + x2 * s1
    assert torch.allclose(rot[0, 0, 11], expected, atol=1e-6)

    # Masked RoPE tables match indexing the full (cos, sin) table directly.
    mask_idx = torch.tensor([[0, 5, 11], [2, 6, 9]])
    cos_m, sin_m = rope_cos_sin_3d(head_dim=14, grid_size=(2, 2, 3), mask_indices=mask_idx)
    assert cos_m.shape == (2, 1, 3, 12)
    for b in range(2):
        assert torch.allclose(cos_m[b, 0], cos[0, 0, mask_idx[b]], atol=1e-6)
        assert torch.allclose(sin_m[b, 0], sin[0, 0, mask_idx[b]], atol=1e-6)

    # VideoViTEncoder with pos_embed_type="rope" has pos_embed=None and handles variable (T, H, W).
    enc = VideoViTEncoder(
        num_frames=4,
        img_size=16,
        patch_size=8,
        tubelet_size=2,
        embed_dim=48,
        depth=2,
        heads=4,
        pos_embed_type="rope",
        norm_eps=1e-6,
    )
    assert enc.pos_embed is None
    assert "pos_embed" not in enc.state_dict()
    assert enc(torch.randn(2, 3, 4, 16, 16)).shape == (2, 2 * 2 * 2, 48)
    assert enc(torch.randn(1, 3, 2, 16, 16)).shape == (1, 1 * 2 * 2, 48)
    assert enc(torch.randn(1, 3, 6, 24, 16)).shape == (1, 3 * 3 * 2, 48)
    assert enc(torch.randn(2, 3, 4, 16, 16), mask_indices=torch.tensor([[0, 3, 7], [1, 4, 6]])).shape == (2, 3, 48)

    # Works cleanly under selective activation checkpointing (train forward + backward).
    apply_activation_checkpointing(enc)
    enc.train()
    vid = torch.randn(2, 3, 4, 16, 16, requires_grad=True)
    enc(vid).sum().backward()
    assert vid.grad is not None and enc.tubelet_embed.weight.grad is not None

    # Registry forwards pos_embed_type="rope" and rope_theta.
    built = build_encoder(
        EncoderConfig(
            name="video_vit",
            num_frames=4,
            tubelet_size=2,
            img_size=16,
            patch_size=8,
            embed_dim=48,
            depth=1,
            heads=4,
            extra={"pos_embed_type": "rope", "rope_theta": 5000.0, "norm_eps": 1e-6},
        )
    )
    assert isinstance(built, VideoViTEncoder)
    assert built.pos_embed_type == "rope" and built.pos_embed is None
    assert built.rope_theta == pytest.approx(5000.0)

    with pytest.raises(ValueError, match="head_dim"):
        VideoViTEncoder(
            num_frames=4, img_size=16, patch_size=8, tubelet_size=2,
            embed_dim=16, depth=1, heads=4, pos_embed_type="rope",
        )


def _tiny_video_vit(pos_embed_type: str, num_register_tokens: int = 0) -> VideoViTEncoder:
    return VideoViTEncoder(
        num_frames=4,
        img_size=16,
        patch_size=8,
        tubelet_size=2,
        embed_dim=48,
        depth=2,
        heads=4,
        pos_embed_type=pos_embed_type,
        num_register_tokens=num_register_tokens,
    )


def test_register_tokens_default_is_unchanged_and_init_order_is_kept():
    torch.manual_seed(0)
    base = ViTEncoder(img_size=16, patch_size=8, embed_dim=32, depth=2, heads=4)
    torch.manual_seed(0)
    regs = ViTEncoder(
        img_size=16, patch_size=8, embed_dim=32, depth=2, heads=4, num_register_tokens=3
    )
    assert base.register_tokens is None and "register_tokens" not in base.state_dict()
    assert regs.register_tokens.shape == (1, 3, 32)
    # Registers draw from the RNG last, so every other parameter matches the default model.
    reg_state = regs.state_dict()
    assert reg_state.keys() - base.state_dict().keys() == {"register_tokens"}
    for name, value in base.state_dict().items():
        assert torch.equal(value, reg_state[name]), name

    for pos in ("learned", "sincos", "rope"):
        torch.manual_seed(1)
        vbase = _tiny_video_vit(pos)
        torch.manual_seed(1)
        vregs = _tiny_video_vit(pos, num_register_tokens=2)
        assert vbase.register_tokens is None and "register_tokens" not in vbase.state_dict()
        vreg_state = vregs.state_dict()
        assert vreg_state.keys() - vbase.state_dict().keys() == {"register_tokens"}
        for name, value in vbase.state_dict().items():
            assert torch.equal(value, vreg_state[name]), (pos, name)

    with pytest.raises(ValueError, match="num_register_tokens"):
        ViTEncoder(img_size=16, patch_size=8, embed_dim=32, depth=1, heads=4, num_register_tokens=-1)
    with pytest.raises(ValueError, match="num_register_tokens"):
        _tiny_video_vit("learned", num_register_tokens=-1)


@pytest.mark.parametrize("use_cls_token", [True, False])
def test_vit_register_tokens_shapes_masking_and_gradients(use_cls_token):
    torch.manual_seed(0)
    kwargs = dict(img_size=16, patch_size=4, embed_dim=32, depth=2, heads=4, use_cls_token=use_cls_token)
    base = ViTEncoder(**kwargs).eval()
    enc = ViTEncoder(**kwargs, num_register_tokens=4).eval()
    enc.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        enc.register_tokens.normal_()
    x = torch.randn(2, 3, 16, 16)
    mask = torch.tensor([[0, 3, 5, 9, 15], [1, 2, 7, 8, 14]])
    prefix = 1 if use_cls_token else 0

    # Register tokens never appear in any output, with or without a context mask.
    assert enc(x, return_tokens="patches").shape == (2, 16, 32)
    assert enc(x, return_tokens="patches", pool=2).shape == (2, 4, 32)
    assert enc(x, return_tokens="all").shape == (2, prefix + 16, 32)
    assert enc(x, mask_indices=mask, return_tokens="patches").shape == (2, 5, 32)
    assert enc(x, mask_indices=mask, return_tokens="all").shape == (2, prefix + 5, 32)
    if use_cls_token:
        assert enc(x).shape == (2, 32)
        assert enc(x, mask_indices=mask).shape == (2, 32)

    # Same weights, but the registers take part in attention, so the patch tokens change.
    with torch.no_grad():
        assert not torch.allclose(enc(x, return_tokens="patches"), base(x, return_tokens="patches"))

    # Registers carry no position: permuting them leaves every output unchanged.
    with torch.no_grad():
        out = enc(x, mask_indices=mask, return_tokens="all")
        enc.register_tokens.copy_(enc.register_tokens.flip(1))
        assert torch.allclose(enc(x, mask_indices=mask, return_tokens="all"), out, atol=1e-5)

    enc.train()
    enc(x, mask_indices=mask, return_tokens="patches").pow(2).sum().backward()
    assert enc.register_tokens.grad is not None
    assert enc.register_tokens.grad.abs().sum() > 0


@pytest.mark.parametrize("pos_embed_type", ["learned", "sincos", "rope"])
def test_video_vit_register_tokens_shapes_masking_rope_and_gradients(pos_embed_type):
    torch.manual_seed(0)
    base = _tiny_video_vit(pos_embed_type).eval()
    enc = _tiny_video_vit(pos_embed_type, num_register_tokens=3).eval()
    enc.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        enc.register_tokens.normal_()
    video = torch.randn(2, 3, 4, 16, 16)
    mask = torch.tensor([[0, 3, 7], [1, 4, 6]])

    assert enc(video).shape == (2, 8, 48)
    assert enc(video, mask_indices=mask).shape == (2, 3, 48)
    if pos_embed_type == "rope":
        assert enc(torch.randn(1, 3, 6, 24, 16), mask_indices=mask[:1]).shape == (1, 3, 48)

    with torch.no_grad():
        assert not torch.allclose(enc(video), base(video))
        # No position embedding or RoPE on registers: permuting them changes nothing.
        out = enc(video, mask_indices=mask)
        enc.register_tokens.copy_(enc.register_tokens.flip(1))
        assert torch.allclose(enc(video, mask_indices=mask), out, atol=1e-5)

    enc.train()
    enc(video, mask_indices=mask).pow(2).sum().backward()
    assert enc.register_tokens.grad is not None
    assert enc.register_tokens.grad.abs().sum() > 0


def test_encoder_registry_builds_register_tokens():
    from cleanjepa.configs import EncoderConfig

    vit = build_encoder(
        EncoderConfig(
            name="vit", img_size=16, patch_size=8, embed_dim=32, depth=1, heads=4,
            extra={"num_register_tokens": 4},
        )
    )
    assert isinstance(vit, ViTEncoder) and vit.register_tokens.shape == (1, 4, 32)
    video = build_encoder(
        EncoderConfig(
            name="video_vit", num_frames=4, tubelet_size=2, img_size=16, patch_size=8,
            embed_dim=48, depth=1, heads=4,
            extra={"pos_embed_type": "rope", "num_register_tokens": 2},
        )
    )
    assert isinstance(video, VideoViTEncoder) and video.register_tokens.shape == (1, 2, 48)
    plain = build_encoder(
        {"encoder": "vit", "img_size": 16, "patch_size": 8, "embed_dim": 32, "depth": 1, "heads": 4}
    )
    assert plain.num_register_tokens == 0 and plain.register_tokens is None


def test_world_models_expose_unified_public_contract():
    from cleanjepa.checkpoint import model_builder_action_dim
    from cleanjepa.models import (
        ACPredictor,
        HierarchicalLevel,
        HJEPAWorldModel,
        LeWAM,
        VJEPA2ACWorldModel,
    )

    eval_plan = _load_recipe("eval_plan")

    enc = _tiny_encoder()
    wm = JEPAWorldModel(enc, action_dim=6, embed_dim=32, history_size=3, **TINY_MODEL)
    assert (wm.action_dim, wm.embed_dim, wm.history_size) == (6, 32, 3)
    assert model_builder_action_dim(wm) == 6
    assert eval_plan.model_action_dim(wm) == 6

    lewam = LeWAM(
        _tiny_encoder(), action_dim=2, frameskip=5, z_dim=16, proj_hidden=32,
        d_model=16, n_heads=2, depth=1, history_len=2,
    )
    assert (lewam.action_dim, lewam.embed_dim, lewam.history_size) == (10, 16, 2)
    assert model_builder_action_dim(lewam) == 2
    assert eval_plan.model_action_dim(lewam) == 10

    lvl2 = HierarchicalLevel(
        input_dim=32, embed_dim=24, action_dim=4, temporal_stride=2, temporal_window_size=1,
        history_size=2, predictor_depth=1, predictor_heads=2, predictor_mlp_dim=32,
        projector_hidden_dim=32,
    )
    hjepa = HJEPAWorldModel(wm, [lvl2])
    assert (hjepa.action_dim, hjepa.embed_dim, hjepa.history_size) == (6, 32, 3)
    assert model_builder_action_dim(hjepa) == 6
    assert eval_plan.model_action_dim(hjepa) == 6

    ac_enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=24, depth=1, heads=2)
    ac_pred = ACPredictor(embed_dim=24, action_dim=7, grid_size=(2, 2), pred_dim=24, depth=1, heads=2)
    vjepa_ac = VJEPA2ACWorldModel(ac_enc, ac_pred, history_size=4)
    assert (ac_pred.action_dim, ac_pred.embed_dim) == (7, 24)
    assert (vjepa_ac.action_dim, vjepa_ac.embed_dim, vjepa_ac.history_size) == (7, 24, 4)
    assert model_builder_action_dim(vjepa_ac) == 7
    assert eval_plan.model_action_dim(vjepa_ac) == 7

    class _CustomWorldModel(torch.nn.Module):
        action_dim = 9

    assert eval_plan.model_action_dim(_CustomWorldModel()) == 9


def test_v2_public_exports():
    import cleanjepa
    import cleanjepa.systems as systems

    expected_top = (
        "VALID_EXECUTION_STRATEGIES",
        "ExecutionPlan",
        "plan_execution",
        "VALID_COST_STRATEGIES",
        "estimate_branch_attention_cost",
        "estimate_plan_cost",
        "VALID_ATTENTION_BACKENDS",
        "encode_once_and_gather",
        "execute_branch_transformer",
        "gather_tokens",
        "reduce_stat_axes",
        "resolve_target",
        "shared_prefix_sdpa",
        "fused_branch_prefix_attention",
    )
    for name in expected_top:
        assert hasattr(cleanjepa, name), f"Missing cleanjepa.{name}"
        assert name in cleanjepa.__all__, f"Missing {name} in cleanjepa.__all__"
    assert hasattr(systems, "fused_branch_prefix_attention")
    assert "fused_branch_prefix_attention" in systems.__all__


def test_masked_predictor_shared_prefix_and_forward_relations():
    from cleanjepa import (
        PredictionGraph,
        PredictionRelation,
        check_step_equivalence,
        check_visibility,
        visibility_attention_mask,
    )

    torch.manual_seed(0)
    B, N, Mc, K, Mb, D, Dp = 2, 24, 8, 3, 4, 16, 24
    pred_default = MaskedPredictor(N, D, pred_dim=Dp, depth=2, heads=3, independent_targets=True)
    pred_shared = MaskedPredictor(
        N, D, pred_dim=Dp, depth=2, heads=3, independent_targets=True, context_reads_target=False
    )
    assert list(pred_shared.state_dict()) == list(pred_default.state_dict())
    pred_shared.load_state_dict(pred_default.state_dict())

    ctx = torch.randn(B, Mc, D, requires_grad=True)
    perm = torch.stack([torch.randperm(N) for _ in range(B)])
    ctx_idx = perm[:, :Mc]
    tgt_blocks = perm[:, Mc : Mc + K * Mb].reshape(B, K, Mb)
    targets = torch.randn(B, K, Mb, D)

    # Reference K-pass loop with isolated visibility (context never attends to target).
    iso_mask = visibility_attention_mask(Mc, Mb, visibility="isolated")

    def ref_isolated_loop():
        pos = pred_shared.pos_embed.expand(B, -1, -1)
        c = pred_shared.in_proj(ctx) + torch.gather(pos, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, Dp))
        outs = []
        for k in range(K):
            t_pos = torch.gather(pos, 1, tgt_blocks[:, k].unsqueeze(-1).expand(-1, -1, Dp))
            x = torch.cat([c, pred_shared.mask_token[0] + t_pos], dim=1)
            for blk in pred_shared.blocks:
                x = blk(x, attn_mask=iso_mask)
            outs.append(pred_shared.out_proj(pred_shared.norm(x[:, Mc:])))
        out = torch.stack(outs, dim=1)
        return out, (out - targets).square().mean()

    def opt_shared_forward():
        out = pred_shared(ctx, ctx_idx, tgt_blocks)
        return out, (out - targets).square().mean()

    tracked = [*pred_shared.parameters(), ctx]
    eq = check_step_equivalence(ref_isolated_loop, opt_shared_forward, tracked)
    assert eq.passed, eq

    # Visibility isolation and deliberate leak control.
    perturbed = tgt_blocks.clone()
    perturbed[:, 1] = tgt_blocks[:, 2].flip(1)
    vis_ok = check_visibility(
        lambda c, b: pred_shared(c, ctx_idx, b)[:, 0],
        (ctx.detach(), tgt_blocks),
        (ctx.detach(), perturbed),
        grad_input_index=0,
    )
    assert vis_ok.passed
    vis_leak = check_visibility(
        lambda c, b: pred_shared(c, ctx_idx, b, independent_targets=False, context_reads_target=True)[:, 0],
        (ctx.detach(), tgt_blocks),
        (ctx.detach(), perturbed),
        grad_input_index=0,
    )
    assert not vis_leak.passed

    # forward_relations: isolated shared-prefix, isolated bidirectional, full, and mixed lengths.
    iso_graph = PredictionGraph(
        tuple(
            PredictionRelation(
                name=f"b{k}",
                source="ctx",
                target="tgt",
                source_indices=ctx_idx,
                target_indices=tgt_blocks[:, k],
                group="g",
                visibility="isolated",
                context_reads_target=False,
            )
            for k in range(K)
        )
    )
    eq_rel = check_step_equivalence(
        ref_isolated_loop,
        lambda: (
            (out := torch.stack(list(pred_shared.forward_relations(ctx, iso_graph).values()), dim=1)),
            (out - targets).square().mean(),
        ),
        tracked,
    )
    assert eq_rel.passed, eq_rel

    bidir_graph = PredictionGraph(
        tuple(
            PredictionRelation(
                name=f"b{k}",
                source="ctx",
                target="tgt",
                source_indices=ctx_idx,
                target_indices=tgt_blocks[:, k],
                group="g",
                visibility="isolated",
                context_reads_target=True,
            )
            for k in range(K)
        )
    )
    with torch.no_grad():
        bidir_out = torch.stack(list(pred_default.forward_relations(ctx, bidir_graph).values()), dim=1)
        assert torch.allclose(bidir_out, pred_default(ctx, ctx_idx, tgt_blocks), atol=1e-5)

        full_rel = PredictionRelation(
            name="all",
            source="ctx",
            target="tgt",
            source_indices=ctx_idx,
            target_indices=tgt_blocks.reshape(B, K * Mb),
            visibility="full",
        )
        full_out = pred_default.forward_relations(ctx, [full_rel])["all"]
        assert torch.allclose(
            full_out,
            pred_default(ctx, ctx_idx, tgt_blocks.reshape(B, K * Mb), independent_targets=False),
            atol=1e-5,
        )

        # Mixed target lengths yield multiple plans and preserve relation order.
        mixed = [
            PredictionRelation(
                name="short", source="ctx", target="tgt", source_indices=ctx_idx,
                target_indices=tgt_blocks[:, 0, :2], visibility="isolated", context_reads_target=False,
            ),
            PredictionRelation(
                name="long", source="ctx", target="tgt", source_indices=ctx_idx,
                target_indices=tgt_blocks[:, 1], visibility="isolated", context_reads_target=False,
            ),
        ]
        mixed_out = pred_shared.forward_relations(ctx, mixed)
        assert list(mixed_out) == ["short", "long"]
        assert torch.allclose(mixed_out["short"], pred_shared(ctx, ctx_idx, tgt_blocks[:, 0, :2], independent_targets=False), atol=1e-5)
        assert torch.allclose(mixed_out["long"], pred_shared(ctx, ctx_idx, tgt_blocks[:, 1], independent_targets=False), atol=1e-5)

    with pytest.raises(ValueError, match="source_indices"):
        pred_shared.forward_relations(
            ctx, [PredictionRelation(name="bad", source="ctx", target="tgt", target_indices=tgt_blocks[:, 0])]
        )

    from cleanjepa import build_predictor

    built = build_predictor(
        {
            "name": "masked",
            "num_tokens": N,
            "enc_dim": D,
            "pred_dim": Dp,
            "depth": 2,
            "heads": 3,
            "independent_targets": True,
            "context_reads_target": False,
        }
    )
    assert built.context_reads_target is False


def test_masked_predictor_forward_relations_semantics_errors_and_order():
    from cleanjepa import PredictionRelation, check_step_equivalence, check_visibility

    torch.manual_seed(1)
    B, N, Mc, K, Mb, D, Dp, PR = 2, 25, 5, 3, 3, 12, 16, PredictionRelation
    pred = MaskedPredictor(N, D, pred_dim=Dp, depth=2, heads=2, pos_embed_type="sincos")
    ctx = torch.randn(B, Mc, D, requires_grad=True)
    perm = torch.stack([torch.randperm(N) for _ in range(B)])
    ctx_idx, tgt_3d = perm[:, :Mc], perm[:, Mc : Mc + K * Mb].reshape(B, K, Mb)
    tgt_pert = tgt_3d.clone()
    tgt_pert[:, 1] = perm[:, Mc + K * Mb : Mc + K * Mb + Mb]
    c0, w, tracked = ctx.detach(), torch.randn(B, K, Mb, D), [*pred.parameters(), ctx]
    fr = pred.forward_relations
    def _r(name, tgt, vis="isolated", **kw):
        return PR(name, "ctx", "tgt", ctx_idx, tgt, visibility=vis, **kw)
    def _rels(blks, vis, crt=None):
        return [_r(f"r{k}", blks[:, k], vis, group="g", context_reads_target=crt) for k in range(K)]
    def _vis(fn):
        return check_visibility(fn, (c0, tgt_3d), (c0, tgt_pert), grad_input_index=0)
    def _eq(ref_fn, opt_fn):
        res = check_step_equivalence(
            lambda: ((o := ref_fn()), (o * w).sum()),
            lambda: ((o := opt_fn()), (o * w).sum()), tracked,
        )
        assert res.passed, res
    # Grouped 2D full attends jointly (forward/grad parity + leak); isolated blocks leaks.
    _eq(lambda: pred(ctx, ctx_idx, tgt_3d, independent_targets=False),
        lambda: torch.stack(list(fr(ctx, _rels(tgt_3d, "full")).values()), dim=1))
    fv = _vis(lambda c, b: fr(c, _rels(b, "full"))["r0"])
    assert not fv.passed and fv.max_output_delta > 1e-4 and fv.max_grad_delta > 1e-4
    for crt in (False, True):
        assert _vis(lambda c, b, cr=crt: fr(c, _rels(b, "isolated", cr))["r0"]).passed
    # 3D target_indices: isolated shared-prefix parity + isolation vs full joint leak.
    iso_3d = _r("b3d", tgt_3d)
    _eq(lambda: pred(ctx, ctx_idx, tgt_3d, context_reads_target=False),
        lambda: fr(ctx, [iso_3d])["b3d"])
    assert _vis(lambda c, b: fr(c, [_r("b", b)])["b"][:, 0]).passed
    l3 = _vis(lambda c, b: fr(c, [_r("f", b, "full")])["f"][:, 0])
    assert not l3.passed and l3.max_output_delta > 1e-4 and l3.max_grad_delta > 1e-4
    # Heterogeneous plans (split 3D, interleaved grouped 2D, singleton 2D) preserve order.
    het = [
        iso_3d, _r("a", tgt_3d[:, 0], group="g"), _r("s", tgt_3d[:, 1, :2], "full"),
        _r("b", tgt_3d[:, 2], group="g"), _r("b2", tgt_3d.flip(1)), _r("f", tgt_3d, "full"),
    ]
    with torch.no_grad():
        out = fr(ctx, het)
        assert list(out) == [r.name for r in het]
        ref = pred(ctx, ctx_idx, tgt_3d, context_reads_target=False)
        refs = {
            "b3d": ref, "a": ref[:, 0], "b": ref[:, 2], "s": pred(ctx, ctx_idx, tgt_3d[:, 1, :2]),
            "b2": pred(ctx, ctx_idx, tgt_3d.flip(1), context_reads_target=False),
            "f": pred(ctx, ctx_idx, tgt_3d, independent_targets=False),
        }
        assert all(torch.allclose(out[k], v, atol=1e-5) for k, v in refs.items())
    # Reject distinct source name, distinct source_indices object (same values), and condition.
    for rels, match in (
        ([het[1], PR("x", "other", "tgt", ctx_idx, tgt_3d[:, 1])], "source"),
        ([het[1], PR("x", "ctx", "tgt", ctx_idx.clone(), tgt_3d[:, 1])], "source_indices"),
        ([_r("c", tgt_3d[:, 0], condition=torch.randn(B, 2))], "condition"),
    ):
        with pytest.raises(ValueError, match=match):
            fr(ctx, rels)


def test_masked_predictor_batched_dropout_and_custom_blocks():
    from cleanjepa import check_step_equivalence

    class _NoOutputStart(torch.nn.Module):
        def __init__(self, blk):
            super().__init__()
            self.blk = blk

        def forward(self, x):
            return self.blk(x)

    torch.manual_seed(0)
    B, N, Mc, K, Mb, D, Dp = 2, 16, 4, 3, 3, 12, 16
    pred = MaskedPredictor(N, D, pred_dim=Dp, depth=2, heads=2)
    ctx, tgt = torch.randn(B, Mc, D, requires_grad=True), torch.randn(B, K, Mb, D)
    perm = torch.stack([torch.randperm(N) for _ in range(B)])
    ctx_idx, tgt_3d = perm[:, :Mc], perm[:, Mc : Mc + K * Mb].reshape(B, K, Mb)
    assert torch.equal(pred(ctx, ctx_idx, tgt_3d[:, :1])[:, 0], pred(ctx, ctx_idx, tgt_3d[:, 0]))

    def _run(batched: bool, seed: int = 123):
        torch.manual_seed(seed)
        out = (
            pred(ctx, ctx_idx, tgt_3d)
            if batched
            else torch.stack([pred(ctx, ctx_idx, tgt_3d[:, k]) for k in range(K)], dim=1)
        )
        return out, (out - tgt).square().mean()

    cases = (
        ([TransformerBlock(Dp, 2, dropout=0.25) for _ in range(2)], True),
        ([_NoOutputStart(TransformerBlock(Dp, 2)) for _ in range(2)], False),
    )
    for blocks, stochastic in cases:
        pred.blocks = torch.nn.ModuleList(blocks).train()
        eq = check_step_equivalence(
            lambda: _run(False), lambda: _run(True), [*pred.parameters(), ctx], atol=1e-6, rtol=1e-5
        )
        assert eq.passed, eq
        assert not stochastic or not torch.allclose(_run(True, 123)[0], _run(True, 124)[0])


def test_ar_predictor_predict_branches_parity_and_isolation():
    from cleanjepa import check_step_equivalence, check_visibility

    torch.manual_seed(0)
    B, T_p, K, T_b, D = 2, 4, 3, 3, 16
    pred = ARPredictor(num_frames=8, embed_dim=D, depth=2, heads=2, dim_head=8, mlp_dim=32, dropout=0.0)
    with torch.no_grad():
        for blk in pred.layers:
            torch.nn.init.normal_(blk.ada[-1].weight, std=0.2)
            torch.nn.init.normal_(blk.ada[-1].bias, std=0.2)

    prefix = torch.randn(B, T_p, D, requires_grad=True)
    branches = torch.randn(B, K, T_b, D, requires_grad=True)
    prefix_cond = torch.randn(B, T_p, D, requires_grad=True)
    branch_cond = torch.randn(B, K, T_b, D, requires_grad=True)
    targets = torch.randn(B, K, T_b, D)
    tracked = [*pred.parameters(), prefix, branches, prefix_cond, branch_cond]

    def ref_loop():
        outs = [
            pred(
                torch.cat([prefix, branches[:, k]], dim=1),
                torch.cat([prefix_cond, branch_cond[:, k]], dim=1),
            )[:, T_p:]
            for k in range(K)
        ]
        out = torch.stack(outs, dim=1)
        return out, (out - targets).square().mean()

    for backend in ("sdpa", "packed", "auto"):
        eq = check_step_equivalence(
            ref_loop,
            lambda b=backend: (
                (out := pred.predict_branches(prefix, branches, prefix_cond, branch_cond, backend=b)),
                (out - targets).square().mean(),
            ),
            tracked,
        )
        assert eq.passed, (backend, eq)

    # Verify prefix reuse (MLP called once on T_p in layer 0, skipped completely for prefix on last layer).
    mlp_shapes: list[tuple[int, ...]] = []
    hooks = [blk.mlp.register_forward_hook(lambda _m, inp, _o: mlp_shapes.append(tuple(inp[0].shape))) for blk in pred.layers]
    try:
        with torch.no_grad():
            pred.predict_branches(prefix, branches, prefix_cond, branch_cond)
    finally:
        for h in hooks:
            h.remove()
    assert mlp_shapes == [(B, T_p, D), (B, K, T_b, D), (B, K, T_b, D)]

    # Empty prefix (T_p=0) also matches reference.
    empty_p = prefix[:, :0]
    empty_pc = prefix_cond[:, :0]
    with torch.no_grad():
        got_empty = pred.predict_branches(empty_p, branches, empty_pc, branch_cond)
        ref_empty = torch.stack([pred(branches[:, k], branch_cond[:, k]) for k in range(K)], dim=1)
        assert torch.allclose(got_empty, ref_empty, atol=1e-5)

    # Branch isolation and within-branch causality.
    pert_b = branches.detach().clone()
    pert_bc = branch_cond.detach().clone()
    pert_b[:, 1] += 2.0
    pert_bc[:, 1] -= 3.0
    vis_branch = check_visibility(
        lambda p, b, pc, bc: pred.predict_branches(p, b, pc, bc)[:, 0],
        (prefix.detach(), branches.detach(), prefix_cond.detach(), branch_cond.detach()),
        (prefix.detach(), pert_b, prefix_cond.detach(), pert_bc),
        grad_input_index=0,
    )
    assert vis_branch.passed

    future_b = branches.detach().clone()
    future_bc = branch_cond.detach().clone()
    future_b[:, :, 1:] += 2.0
    future_bc[:, :, 1:] -= 2.0
    vis_causal = check_visibility(
        lambda p, b, pc, bc: pred.predict_branches(p, b, pc, bc)[:, :, :1],
        (prefix.detach(), branches.detach(), prefix_cond.detach(), branch_cond.detach()),
        (prefix.detach(), future_b, prefix_cond.detach(), future_bc),
        grad_input_index=0,
    )
    assert vis_causal.passed

    with pytest.raises(ValueError, match="num_frames"):
        pred.predict_branches(
            torch.randn(B, 6, D), torch.randn(B, K, 4, D), torch.randn(B, 6, D), torch.randn(B, K, 4, D)
        )


@pytest.mark.parametrize("head_mode", ["direct", "residual"])
def test_jepa_world_model_predict_branches_parity(head_mode):
    from cleanjepa import check_step_equivalence
    from cleanjepa.models.jepa import autoregressive_rollout

    torch.manual_seed(0)
    B, H, K, A, D = 2, 3, 4, 2, 16
    wm = JEPAWorldModel(
        _tiny_encoder(),
        action_dim=A,
        embed_dim=D,
        history_size=3,
        representation="cls",
        head_mode=head_mode,
        predictor_head="linear",
        predictor_depth=2,
        predictor_heads=2,
        predictor_dim_head=8,
        predictor_mlp_dim=32,
        projector_hidden_dim=32,
        dropout=0.0,
    )
    with torch.no_grad():
        for blk in wm.predictor.layers:
            torch.nn.init.normal_(blk.ada[-1].weight, std=0.2)
            torch.nn.init.normal_(blk.ada[-1].bias, std=0.2)
        if head_mode == "residual":
            torch.nn.init.normal_(wm.pred_head.weight, std=0.1)

    hist = torch.randn(B, H, D, requires_grad=True)
    past_act = torch.randn(B, H - 1, A, requires_grad=True)
    next_act = torch.randn(B, K, A, requires_grad=True)
    tgt_1 = torch.randn(B, K, D)
    params = [*wm.predictor.parameters(), *wm.action_encoder.parameters(), *wm.pred_head.parameters()]

    # Mode 1: single-step 3D branch_actions (B, K, A) -> (B, K, D).
    eq_1 = check_step_equivalence(
        lambda: (
            (
                out := torch.stack(
                    [
                        wm.predict(
                            hist,
                            wm.encode_actions(torch.cat([past_act, next_act[:, k : k + 1]], dim=1)),
                        )[:, -1]
                        for k in range(K)
                    ],
                    dim=1,
                )
            ),
            (out - tgt_1).square().mean(),
        ),
        lambda: (
            (out := wm.predict_branches(hist, next_act, past_actions=past_act)),
            (out - tgt_1).square().mean(),
        ),
        [*params, hist, past_act, next_act],
    )
    assert eq_1.passed, eq_1

    # Mode 2: multi-step rollout 4D branch_actions (B, K, T_b=4, A) crossing history_size=3.
    roll_act = torch.randn(B, K, 4, A, requires_grad=True)
    tgt_roll = torch.randn(B, K, 4, D)
    eq_roll = check_step_equivalence(
        lambda: (
            (
                out := torch.stack(
                    [
                        autoregressive_rollout(
                            wm, hist, torch.cat([past_act, roll_act[:, k]], dim=1)
                        )[:, H:]
                        for k in range(K)
                    ],
                    dim=1,
                )
            ),
            (out - tgt_roll).square().mean(),
        ),
        lambda: (
            (out := wm.predict_branches(hist, roll_act, past_actions=past_act)),
            (out - tgt_roll).square().mean(),
        ),
        [*params, hist, past_act, roll_act],
    )
    assert eq_roll.passed, eq_roll

    # Mode 3: teacher-forced multi-branch (branch_emb provided).
    tf_hist = torch.randn(B, 1, D, requires_grad=True)
    tf_past = torch.randn(B, 1, A, requires_grad=True)
    tf_branch_emb = torch.randn(B, K, 2, D, requires_grad=True)
    tf_branch_act = torch.randn(B, K, 2, A, requires_grad=True)
    tgt_tf = torch.randn(B, K, 2, D)
    eq_tf = check_step_equivalence(
        lambda: (
            (
                out := torch.stack(
                    [
                        wm.predict(
                            torch.cat([tf_hist, tf_branch_emb[:, k]], dim=1),
                            wm.encode_actions(torch.cat([tf_past, tf_branch_act[:, k]], dim=1)),
                        )[:, 1:]
                        for k in range(K)
                    ],
                    dim=1,
                )
            ),
            (out - tgt_tf).square().mean(),
        ),
        lambda: (
            (
                out := wm.predict_branches(
                    tf_hist, tf_branch_act, past_actions=tf_past, branch_emb=tf_branch_emb
                )
            ),
            (out - tgt_tf).square().mean(),
        ),
        [*params, tf_hist, tf_past, tf_branch_emb, tf_branch_act],
    )
    assert eq_tf.passed, eq_tf


def test_jepa_world_model_predict_branches_rejects_patches():
    wm = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=16, history_size=2, representation="patches", pool=2,
        predictor_depth=1, predictor_heads=2, predictor_dim_head=8, predictor_mlp_dim=32, projector_hidden_dim=32,
    )
    with pytest.raises(ValueError, match="representation='cls'"):
        wm.predict_branches(torch.randn(2, 2, 16), torch.randn(2, 3, 2))


def test_vit_multires_pos_embed_interpolation():
    import torch.nn.functional as F

    torch.manual_seed(0)
    enc = ViTEncoder(img_size=224, patch_size=16, embed_dim=16, depth=1, heads=2).eval()

    # Fast path at native 224x224 matches uninterpolated pos_embed bit-for-bit.
    native_pos = enc._interpolate_pos_embed(14, 14)
    assert torch.equal(native_pos, enc.pos_embed[:, 1:])

    x_native = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        got_all = enc(x_native, return_tokens="all")
        patches = enc.patch_embed(x_native).flatten(2).transpose(1, 2) + enc.pos_embed[:, 1:]
        cls = (enc.cls_token + enc.pos_embed[:, :1]).expand(2, -1, -1)
        legacy = enc.norm(enc.blocks[0](torch.cat([cls, patches], dim=1)))
        assert torch.equal(got_all, legacy)
        assert enc(x_native, return_tokens="cls").shape == (2, 16)
        assert enc(x_native, return_tokens="patches").shape == (2, 196, 16)

    # Smaller square 96x96 (6x6 patches) matches explicit bicubic interpolation and shapes.
    x_96 = torch.randn(2, 3, 96, 96)
    expected_pos_6x6 = (
        F.interpolate(
            enc.pos_embed[:, 1:].reshape(1, 14, 14, 16).permute(0, 3, 1, 2).float(),
            size=(6, 6),
            mode="bicubic",
            align_corners=False,
        )
        .permute(0, 2, 3, 1)
        .reshape(1, 36, 16)
        .to(dtype=enc.pos_embed.dtype)
    )
    assert torch.equal(enc._interpolate_pos_embed(6, 6), expected_pos_6x6)
    with torch.no_grad():
        out_96_cls = enc(x_96, return_tokens="cls")
        assert out_96_cls.shape == (2, 16)
        assert enc(x_96, return_tokens="patches").shape == (2, 36, 16)
        assert enc(x_96, return_tokens="patches", pool=2).shape == (2, 9, 16)
        assert enc(x_96, return_tokens="all").shape == (2, 37, 16)

    # Rectangular 64x96 (4x6 = 24 patches) preserves height vs width orientation.
    x_rect = torch.randn(2, 3, 64, 96)
    with torch.no_grad():
        assert enc(x_rect, return_tokens="cls").shape == (2, 16)
        assert enc(x_rect, return_tokens="patches").shape == (2, 24, 16)
        assert enc(x_rect, return_tokens="all").shape == (2, 25, 16)

    ramp_enc = ViTEncoder(img_size=224, patch_size=16, embed_dim=16, depth=1, heads=2).eval()
    rows = torch.linspace(0.0, 1.0, 14).view(14, 1).expand(14, 14)
    cols = torch.linspace(0.0, 1.0, 14).view(1, 14).expand(14, 14)
    with torch.no_grad():
        ramp_enc.pos_embed.zero_()
        ramp_enc.pos_embed[0, 1:, 0] = rows.reshape(-1)
        ramp_enc.pos_embed[0, 1:, 1] = cols.reshape(-1)
        ramp_enc.pos_embed[0, 1:, 2] = 0.75  # Constant channel must stay constant everywhere.
    interp_rect = ramp_enc._interpolate_pos_embed(4, 6).reshape(4, 6, 16)
    assert torch.allclose(interp_rect[:, :, 0], interp_rect[:, :1, 0].expand(4, 6), atol=1e-5)
    assert (interp_rect[1:, 0, 0] > interp_rect[:-1, 0, 0]).all()
    assert torch.allclose(interp_rect[:, :, 1], interp_rect[:1, :, 1].expand(4, 6), atol=1e-5)
    assert (interp_rect[0, 1:, 1] > interp_rect[0, :-1, 1]).all()
    assert torch.allclose(interp_rect[:, :, 2], torch.full((4, 6), 0.75), atol=1e-5)

    # Gradients flow into learned pos_embed (CLS and patch entries) through bicubic interpolation.
    enc.train()
    enc.zero_grad(set_to_none=True)
    enc(x_96, return_tokens="cls").square().mean().backward()
    assert enc.pos_embed.grad is not None
    assert torch.isfinite(enc.pos_embed.grad).all()
    assert enc.pos_embed.grad[:, 0].abs().sum().item() > 0.0
    assert enc.pos_embed.grad[:, 1:].abs().sum().item() > 0.0

    # Fixed sin-cos pos_embed without CLS token also works on rectangular inputs.
    sincos_enc = ViTEncoder(
        img_size=224, patch_size=16, embed_dim=16, depth=1, heads=2,
        use_cls_token=False, pos_embed_type="sincos",
    )
    out_sincos = sincos_enc(x_rect, return_tokens="patches")
    assert out_sincos.shape == (2, 24, 16)
    out_sincos.square().mean().backward()
    assert sincos_enc.patch_embed.weight.grad is not None

    # Non-divisible input resolutions raise a ValueError naming (H, W) and patch_size.
    for bad_hw in ((100, 96), (96, 100)):
        with pytest.raises(ValueError, match=r"patch_size.*16"):
            enc(torch.randn(1, 3, *bad_hw))
