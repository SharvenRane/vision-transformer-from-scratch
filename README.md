# Vision Transformer from scratch

A clean PyTorch implementation of the Vision Transformer (ViT) built up from
its individual parts. The goal here is clarity. Every component lives in one
small module so you can read the forward pass end to end and see exactly how an
image becomes a sequence of tokens and then a set of class logits.

## What is inside

The model in `src/vit.py` is assembled from these pieces:

* **Patch embedding.** A single `Conv2d` whose kernel size and stride both
  equal the patch size. Because the patches do not overlap, the convolution
  doubles as the patch extractor and the linear projection. A 224 by 224 image
  with patch size 16 becomes a grid of 14 by 14, which is 196 tokens.
* **Class token.** One learnable vector is prepended to the patch sequence. Its
  output state, after the encoder, is the representation that feeds the
  classifier.
* **Positional embedding.** A learnable table of shape `(1, num_patches + 1,
  embed_dim)` is added to the token sequence so the model can reason about where
  each patch sat in the image.
* **Transformer encoder.** A stack of pre norm blocks. Each block runs multi
  head self attention and a position wise MLP, each wrapped in a residual
  connection with layer normalization applied before the sublayer.
* **MLP head.** A final layer norm followed by a linear layer that reads the
  class token and produces one score per class.

## Layout

```
src/        the model and its building blocks
tests/      pytest behavior checks
requirements.txt
```

## Quick start

```python
import torch
from src.vit import VisionTransformer

model = VisionTransformer(
    image_size=224,
    patch_size=16,
    num_classes=1000,
    embed_dim=768,
    depth=12,
    num_heads=12,
)
x = torch.randn(2, 3, 224, 224)
logits = model(x)        # shape (2, 1000)
```

The constructor exposes every dimension you would want to vary: image size,
patch size, channel count, class count, embedding width, depth, head count, and
the MLP expansion ratio. A small configuration is plenty for experimentation on
a CPU, and that is exactly what the tests use.

## Tests

The tests are property checks rather than smoke tests. They confirm the output
shape on a full size `(B, 3, 224, 224)` batch, verify the patch count for
several image and patch size combinations, check that the class token adds one
to the sequence length, confirm the attention weights for a token form a proper
probability distribution, show that a zero initialized pre norm block behaves as
the identity, and run a backward pass to make sure gradients reach the patch
projection. They run on CPU with tiny synthetic tensors and download nothing.

Run them with:

```
python -m pytest tests/ -q
```

On the machine where this repo was built, all 16 tests pass in about a second.

## Notes

The implementation favors readability over raw speed. The attention is the
plain scaled dot product form written out by hand so the math is visible rather
than hidden behind a fused kernel. If you want maximum throughput you would swap
the attention for `torch.nn.functional.scaled_dot_product_attention`, but the
version here is meant to be read.
