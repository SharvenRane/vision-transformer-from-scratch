import math

import pytest
import torch

from src.vit import (
    MultiHeadSelfAttention,
    PatchEmbedding,
    TransformerEncoderBlock,
    VisionTransformer,
)


def tiny_vit(**overrides):
    """A small ViT so tests stay fast on CPU."""
    cfg = dict(
        image_size=32,
        patch_size=8,
        in_channels=3,
        num_classes=10,
        embed_dim=24,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
    )
    cfg.update(overrides)
    return VisionTransformer(**cfg)


def test_forward_shape_full_size():
    """A (B, 3, 224, 224) batch maps to (B, num_classes)."""
    model = VisionTransformer(
        image_size=224,
        patch_size=16,
        num_classes=7,
        embed_dim=24,
        depth=1,
        num_heads=4,
        mlp_ratio=2.0,
    )
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 7)


@pytest.mark.parametrize(
    "image_size,patch_size,expected",
    [
        (224, 16, (224 // 16) ** 2),
        (32, 8, 16),
        (48, 16, 9),
        (224, 32, 49),
    ],
)
def test_num_patches_is_correct(image_size, patch_size, expected):
    pe = PatchEmbedding(image_size=image_size, patch_size=patch_size)
    assert pe.num_patches == expected
    x = torch.randn(1, 3, image_size, image_size)
    tokens = pe(x)
    # tokens shape is (B, num_patches, embed_dim)
    assert tokens.shape[1] == expected


def test_sequence_length_includes_class_token():
    """forward_features should produce num_patches + 1 tokens."""
    model = tiny_vit()
    x = torch.randn(3, 3, 32, 32)
    feats = model.forward_features(x)
    expected_tokens = model.patch_embed.num_patches + 1
    assert feats.shape == (3, expected_tokens, 24)


def test_pos_embed_and_cls_token_shapes():
    model = tiny_vit()
    n = model.patch_embed.num_patches
    assert model.cls_token.shape == (1, 1, 24)
    assert model.pos_embed.shape == (1, n + 1, 24)


def test_patch_embed_rejects_non_divisible_size():
    with pytest.raises(ValueError):
        PatchEmbedding(image_size=30, patch_size=16)


def test_patch_embed_rejects_wrong_input_size():
    pe = PatchEmbedding(image_size=32, patch_size=8)
    bad = torch.randn(1, 3, 40, 40)
    with pytest.raises(ValueError):
        pe(bad)


def test_attention_rejects_bad_head_count():
    with pytest.raises(ValueError):
        MultiHeadSelfAttention(embed_dim=24, num_heads=5)


def test_attention_preserves_shape():
    attn = MultiHeadSelfAttention(embed_dim=24, num_heads=4)
    x = torch.randn(2, 17, 24)
    out = attn(x)
    assert out.shape == x.shape


def test_attention_rows_are_probability_distributions():
    """The softmax attention weights for one token sum to one."""
    torch.manual_seed(0)
    embed_dim, num_heads, n = 16, 4, 5
    attn = MultiHeadSelfAttention(embed_dim=embed_dim, num_heads=num_heads)
    x = torch.randn(1, n, embed_dim)

    head_dim = embed_dim // num_heads
    qkv = attn.qkv(x).reshape(1, n, 3, num_heads, head_dim).permute(
        2, 0, 3, 1, 4
    )
    q, k = qkv[0], qkv[1]
    scores = (q @ k.transpose(-2, -1)) * attn.scale
    weights = scores.softmax(dim=-1)
    sums = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_encoder_block_is_residual_at_zero_init():
    """With zeroed sublayer outputs a pre norm block is the identity."""
    block = TransformerEncoderBlock(embed_dim=16, num_heads=4, mlp_ratio=2.0)
    # Zero the final projection of both sublayers so each residual branch is 0.
    with torch.no_grad():
        block.attn.proj.weight.zero_()
        block.attn.proj.bias.zero_()
        block.mlp.fc2.weight.zero_()
        block.mlp.fc2.bias.zero_()
    x = torch.randn(2, 6, 16)
    out = block(x)
    assert torch.allclose(out, x, atol=1e-6)


def test_backward_produces_gradients():
    """A training step should flow gradients into the patch projection."""
    model = tiny_vit()
    model.train()
    x = torch.randn(4, 3, 32, 32)
    target = torch.randint(0, 10, (4,))
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, target)
    loss.backward()
    grad = model.patch_embed.proj.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


def test_batch_independence():
    """Each sample's logits depend only on that sample (eval mode)."""
    model = tiny_vit()
    model.eval()
    a = torch.randn(1, 3, 32, 32)
    b = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out_pair = model(torch.cat([a, b], dim=0))
        out_a = model(a)
    assert torch.allclose(out_pair[0], out_a[0], atol=1e-5)


def test_parameter_count_matches_components():
    """The model exposes the expected learnable tensors."""
    model = tiny_vit()
    names = {n for n, _ in model.named_parameters()}
    assert "cls_token" in names
    assert "pos_embed" in names
    assert "head.weight" in names
    assert any(n.startswith("blocks.0") for n in names)
    assert any(n.startswith("blocks.1") for n in names)
