"""Frame-averaged Charbonnier + VGG19 loss for video restoration."""

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class VDTRCombinedLoss(nn.Module):
    """VDTR loss components with mean reduction for both images and clips.

    Inputs are RGB tensors [B, T, 3, H, W] or [B, 3, H, W]. Like VDTR,
    no ImageNet normalization or clamping is applied. ``perceptual_weight``
    must be tuned for these mean reductions, rather than copied from VDTR.
    """

    def __init__(self, perceptual_weight=0.01, loss_weight=1.0,
                 eps=1e-6, num_perceptual_frames=None):
        super().__init__()
        if perceptual_weight < 0 or loss_weight < 0 or eps <= 0:
            raise ValueError('Loss weights must be nonnegative and eps positive.')
        if num_perceptual_frames is not None:
            if not isinstance(num_perceptual_frames, int) or num_perceptual_frames < 1:
                raise ValueError('num_perceptual_frames must be a positive integer or None.')

        self.perceptual_weight = perceptual_weight
        self.loss_weight = loss_weight
        self.eps = eps
        self.num_perceptual_frames = num_perceptual_frames
        self.layer_weights = {2: 1.0, 7: 0.2, 14: 0.04}
        self.loss_terms = {}
        self.vgg = None
        if perceptual_weight > 0:
            # Lazy import: existing L1 experiments never load VGG weights.
            from torchvision.models import vgg19
            self.vgg = vgg19(pretrained=True).features[:15]
            # Preserve the intended pre-ReLU feature taps at indices 2, 7, 14.
            for layer in self.vgg:
                if isinstance(layer, nn.ReLU):
                    layer.inplace = False
            self.vgg.requires_grad_(False)
            self.vgg.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.vgg is not None:
            self.vgg.eval()
        return self

    def _features(self, frames):
        features = []
        for index, layer in enumerate(self.vgg):
            frames = layer(frames)
            if index in self.layer_weights:
                features.append(frames)
        return features

    def forward(self, pred, target):
        if pred.shape != target.shape or pred.ndim not in (4, 5):
            raise ValueError('Prediction and target must have matching 4D or 5D shapes.')
        if pred.shape[-3] != 3 or min(pred.shape[-2:]) < 4:
            raise ValueError('Expected RGB images with height and width at least 4.')

        # Detach supervision even if a caller supplied a target with gradients.
        target = target.detach()
        charbonnier = torch.sqrt((pred - target).square() + self.eps).mean()
        perceptual = pred.new_zeros(())
        if self.vgg is not None:
            if pred.ndim == 5:
                count = self.num_perceptual_frames
                if count is not None and count < pred.shape[1]:
                    indices = torch.randperm(pred.shape[1], device=pred.device)[:count]
                    pred = pred[:, indices]
                    target = target[:, indices]
                pred = pred.flatten(0, 1)
                target = target.flatten(0, 1)
            pred_features = self._features(pred)
            with torch.no_grad():
                target_features = self._features(target)
            for weight, pred_feature, target_feature in zip(
                    self.layer_weights.values(), pred_features, target_features):
                perceptual = perceptual + weight * F.mse_loss(pred_feature, target_feature)

        weighted_perceptual = self.perceptual_weight * perceptual
        total = self.loss_weight * (charbonnier + weighted_perceptual)
        # Detached scalars allow optional logging without retaining the graph.
        self.loss_terms = {
            'loss_char': charbonnier.detach(),
            'loss_perc': perceptual.detach(),
            'weighted_loss_perc': weighted_perceptual.detach(),
            'loss_total': total.detach(),
        }
        return total
