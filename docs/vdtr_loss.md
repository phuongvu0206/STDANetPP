# Charbonnier + perceptual loss for STDANetPP

This optional experiment supervises every output frame. It uses VDTR's
Charbonnier epsilon and VGG19 feature layers, with mean reductions suitable
for multi-frame output:

```text
char = mean(sqrt((prediction - target)^2 + 1e-6))
perc = MSE_mean(VGG[2](prediction), VGG[2](target))
     + 0.2 * MSE_mean(VGG[7](prediction), VGG[7](target))
     + 0.04 * MSE_mean(VGG[14](prediction), VGG[14](target))
total = loss_weight * (char + perceptual_weight * perc)
```

Both `[B,T,3,H,W]` and `[B,3,H,W]` RGB inputs are accepted. The video axes
are flattened for VGG. Means include batch, time, channels and spatial axes;
duplicating the batch or frames does not rescale either component. Unlike
VDTR's sum reductions, each VGG layer is normalized by its own feature size.
Consequently VDTR's perceptual coefficient `1e-4` is not directly transferable.

The extractor uses pretrained torchvision VGG19 with frozen weights. Prediction
features retain gradients; target features do not. No ImageNet normalization,
resize, crop or clamp is applied inside the loss, following the VDTR input
convention. ReLU is not in-place so that feature taps really are pre-ReLU:
VDTR's original in-place ReLU can overwrite saved intermediate features.

## Usage

From the STDANetPP directory, use the existing training entry point with:

```bash
python basicsr/train.py -opt options/train/STDANetPP_gopro_vdtr_loss.yml
```

The new config copies the original GoPro settings and changes only the
experiment name and loss settings. Set dataset and SpyNet paths for your
machine. For a new restoration run, keep `pretrain_network_g` and `resume_state`
null and do not enable auto-resume. SpyNet remains pretrained as in the original
config. VGG19 must remain pretrained even when training restoration from scratch.
Torchvision downloads VGG19 weights on first use if absent from its torch hub
cache; prepare that cache before running offline.

`perceptual_weight: 0.01` is a provisional starting value, not a calibrated
recommendation. Inspect `loss_char`, `loss_perc`, `weighted_loss_perc` and
`loss_total` on representative batches before a long run. For example, use
`weight = 0.05 * average_char / average_perc` as an initial scale estimate,
then validate gradients, PSNR/SSIM and visual video quality. Do not infer
gradient balance from loss magnitudes alone. `l_pix` remains an alias of the
total for compatibility with the existing loop. Component logs are before the
outer `loss_weight`, while `loss_total` includes it.

`num_perceptual_frames: null` applies VGG to all frames. A positive integer,
such as 4, uniformly samples that many distinct time indices per iteration
(shared across the batch and prediction/target). Charbonnier still supervises
all frames. Counts at least as large as the clip length use every frame.
For 4D inputs this option has no effect. Sampling reduces VGG work and memory,
but does not reduce STDANetPP's own clip activation memory. Zero perceptual
weight skips VGG construction entirely. No temporal consistency loss is added.

## Checks and removal

```bash
python -m pytest tests/test_vdtr_loss.py -q
```

Tests run on CPU using small VGG-style layers instead of downloading weights.
They check reductions, gradient routing, sampling and the actual existing
training step with both L1 and the new loss. They do not certify GPU memory
usage or training quality.

To return to L1, select the original config. To remove the implementation,
delete `basicsr/losses/vdtr_loss.py`, the new config, this document and its test.
The optional `loss_terms` logging hook in `image_rvrt_model.py` can also be
removed; it does nothing for the original L1 loss. No architecture, dataset,
optimizer, scheduler or original configuration was changed.
