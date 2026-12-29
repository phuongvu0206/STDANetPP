"""CPU checks without CUDA ops, datasets, or downloading pretrained weights."""

import ast
from collections import OrderedDict
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
import torchvision.models
from torchvision.models.vgg import make_layers
import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def loss_class(monkeypatch):
    registry = load_file('test_registry', ROOT / 'basicsr/utils/registry.py')
    monkeypatch.setitem(sys.modules, 'basicsr.utils.registry', registry)
    # Real VGG-style layers (including in-place ReLU), with fewer channels.
    def vgg19(pretrained):
        assert pretrained is True
        features = make_layers([4, 4, 'M', 8, 8, 'M', 8, 8, 8, 8])
        return SimpleNamespace(features=features)
    monkeypatch.setattr(torchvision.models, 'vgg19', vgg19)
    module = load_file('test_vdtr_loss_module', ROOT / 'basicsr/losses/vdtr_loss.py')
    assert registry.LOSS_REGISTRY.get('VDTRCombinedLoss') is module.VDTRCombinedLoss
    return module.VDTRCombinedLoss


def test_formula_and_gradient(loss_class):
    loss = loss_class(perceptual_weight=0.03)
    pred = torch.rand(1, 2, 3, 8, 8, requires_grad=True)
    target = torch.rand_like(pred, requires_grad=True)
    actual = loss(pred, target)
    frames, gt = pred.flatten(0, 1), target.flatten(0, 1)
    expected_perc = 0
    for index, layer in enumerate(loss.vgg):
        frames, gt = layer(frames), layer(gt)
        if index in loss.layer_weights:
            expected_perc += loss.layer_weights[index] * F.mse_loss(frames, gt)
    expected = ((pred - target).square() + 1e-6).sqrt().mean() + 0.03 * expected_perc
    torch.testing.assert_close(actual, expected)
    # Check perceptual gradient itself, not just the Charbonnier branch.
    grad = torch.autograd.grad(expected_perc, pred, retain_graph=True)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    actual.backward()
    assert pred.grad.abs().sum() > 0
    assert target.grad is None
    assert all(not p.requires_grad and p.grad is None for p in loss.vgg.parameters())
    assert all(not value.requires_grad for value in loss.loss_terms.values())
    loss.train()
    assert not loss.vgg.training


def test_reduction_independent_of_batch_time_and_image_area(loss_class):
    loss = loss_class()
    pred, target = torch.rand(1, 2, 3, 8, 8), torch.rand(1, 2, 3, 8, 8)
    expected = loss(pred, target)
    torch.testing.assert_close(loss(pred.repeat(2, 3, 1, 1, 1),
                                    target.repeat(2, 3, 1, 1, 1)), expected)
    torch.testing.assert_close(loss(pred.flatten(0, 1), target.flatten(0, 1)), expected)
    # With VGG off, duplicating pixels must not rescale the pixel loss.
    char = loss_class(perceptual_weight=0)
    torch.testing.assert_close(char(pred.repeat(1, 1, 1, 2, 2),
                                    target.repeat(1, 1, 1, 2, 2)), char(pred, target))


def test_frame_sampling_keeps_full_clip_charbonnier(loss_class):
    loss = loss_class(num_perceptual_frames=1)
    pred, target = torch.rand(1, 5, 3, 8, 8), torch.rand(1, 5, 3, 8, 8)
    torch.manual_seed(10)
    index = torch.randperm(5)[:1]
    expected_pred = pred[:, index].flatten(0, 1)
    seen = []
    # _features walks the layers, so observe the first layer's input.
    hook = loss.vgg[0].register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    torch.manual_seed(10)
    loss(pred, target)
    hook.remove()
    torch.testing.assert_close(seen[0], expected_pred)
    torch.testing.assert_close(loss.loss_terms['loss_char'],
                               ((pred - target).square() + 1e-6).sqrt().mean())


@pytest.mark.parametrize('options', [{'eps': 0}, {'perceptual_weight': -1},
                                    {'num_perceptual_frames': 0}])
def test_invalid_options(loss_class, options):
    with pytest.raises(ValueError):
        loss_class(**options)


def test_zero_perceptual_weight_skips_vgg(loss_class, monkeypatch):
    def unexpected_download(**kwargs):
        pytest.fail('VGG must not be loaded when perceptual_weight is zero.')
    monkeypatch.setattr(torchvision.models, 'vgg19', unexpected_download)
    loss = loss_class(perceptual_weight=0)
    frames = torch.rand(1, 2, 3, 8, 8)
    torch.testing.assert_close(loss(frames, frames), torch.tensor(0.001))
    assert loss.loss_terms['loss_perc'] == 0
    with pytest.raises(ValueError, match='matching'):
        loss(frames, frames[:, :1])


@pytest.mark.parametrize('new_loss', [False, True])
def test_existing_training_step_and_config(loss_class, new_loss):
    # Run the actual optimize_parameters method without importing CUDA extensions.
    tree = ast.parse((ROOT / 'basicsr/models/image_rvrt_model.py').read_text())
    model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelVRT')
    method = next(n for n in model.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'optimize_parameters')
    class Meter:
        def update(self, value):
            self.value = value
    scope = {'OrderedDict': OrderedDict, 'AverageMeter': Meter}
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<training step>', 'exec'), scope)
    name = 'STDANetPP_gopro_vdtr_loss.yml' if new_loss else 'STDANetPP_gopro.yml'
    config = yaml.safe_load((ROOT / 'options/train' / name).read_text())
    options = deepcopy(config['train']['pixel_opt'])
    kind = options.pop('type')
    if new_loss:
        assert kind == 'VDTRCombinedLoss'
        criterion = loss_class(**options)
    else:
        assert kind == 'L1Loss' and options == {'loss_weight': 1, 'reduction': 'mean'}
        criterion = nn.L1Loss()
    net = nn.Sequential(nn.Conv3d(3, 3, 1))
    # Adapt Conv3d to the repository's [B,T,C,H,W] interface.
    state = SimpleNamespace(
        fix_flow_iter=0, no_fix_flow=False, cri_pix=criterion,
        lq=torch.rand(1, 2, 3, 8, 8), gt=torch.rand(1, 2, 3, 8, 8),
        net_g=lambda x: net(x.transpose(1, 2)).transpose(1, 2),
        optimizer_g=torch.optim.Adam(net.parameters()), log_dict={'l_pix': Meter()},
        reduce_loss_dict=lambda values: {k: v.detach().item() for k, v in values.items()})
    before = net[0].weight.detach().clone()
    scope['optimize_parameters'](state, 1)
    assert not torch.equal(before, net[0].weight)
    assert ('loss_perc' in state.log_dict) == new_loss
