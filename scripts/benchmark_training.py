"""Benchmark real CUDA training compute without dataset I/O or validation."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import statistics
import sys
import time
import types


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=6)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--no-checkpoint-pda', action='store_true')
    parser.add_argument('--no-checkpoint-reconstruction', action='store_true')
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--freeze-flow', action='store_true')
    parser.add_argument('--trace', type=Path, help='Export one extra profiled step to this Chrome trace JSON')
    args = parser.parse_args()
    if args.frames < 2 or args.size < 256 or args.size % 32 or args.batch < 1 or args.steps < 1 or args.warmup < 1:
        parser.error('Use frames>=2, size>=256 divisible by 32, batch/steps/warmup>=1')

    import torch
    from torch.nn import functional as F
    if not torch.cuda.is_available():
        parser.error('CUDA and the compiled MultiScaleDeformableAttention extension are required')
    if args.bf16 and not torch.cuda.is_bf16_supported():
        parser.error('This GPU does not support BF16')
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from basicsr.archs.STDANetPP_arch import STDANetPP, DeformableAttnBlock_PDA, LTFF

    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    model = STDANetPP(mid_channels=144, is_low_res_input=False, spynet_path=None,
                      checkpoint_pda=not args.no_checkpoint_pda,
                      checkpoint_reconstruction=not args.no_checkpoint_reconstruction,
                      check_mirror=False).cuda().train()
    if args.freeze_flow:
        model.spynet.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=4e-4)
    inputs = torch.rand(args.batch, args.frames, 3, args.size, args.size, device='cuda')
    target = torch.rand_like(inputs)

    def step(measure=False, profile=False):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if measure else None
        region = torch.profiler.record_function if profile else lambda _: nullcontext()
        optimizer.zero_grad(set_to_none=True)
        if measure:
            events[0].record()
        with region('train/forward'), torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
            output = model(inputs)
        if measure:
            events[1].record()
        with region('train/loss'):
            loss = F.l1_loss(output.float(), target)
        if measure:
            events[2].record()
        with region('train/backward'):
            loss.backward()
        if measure:
            events[3].record()
        with region('train/optimizer'):
            optimizer.step()
        if measure:
            events[4].record()
        return events

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples, wall = [], []
    for _ in range(args.steps):
        start = time.perf_counter()
        events = step(measure=True)
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - start) * 1000)
        samples.append([events[i].elapsed_time(events[i+1]) for i in range(4)])
    result = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), config=vars(args).copy(),
                  median_ms={name: statistics.median(s[i] for s in samples)
                             for i, name in enumerate(['forward', 'loss', 'backward', 'optimizer'])},
                  median_step_wall_ms=statistics.median(wall),
                  peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
    result['config']['trace'] = str(args.trace) if args.trace else None
    print(json.dumps(result, indent=2))

    if args.trace:
        # Instrument only the extra profiling step, not the timed samples.
        def instrument(obj, method_name, label):
            original = getattr(obj, method_name)
            def wrapped(self, *a, **kw):
                name = f'{label}/{a[2]}' if method_name == 'propagate' else label
                with torch.profiler.record_function(name):
                    return original(*a, **kw)
            setattr(obj, method_name, types.MethodType(wrapped, obj))
        for method in ['compute_flow', 'propagate', 'upsample']:
            instrument(model, method, method)
        for module in model.modules():
            if isinstance(module, (DeformableAttnBlock_PDA, LTFF)):
                instrument(module, 'forward', type(module).__name__)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True, profile_memory=True) as prof:
            step(profile=True)
            torch.cuda.synchronize()
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(args.trace))
        print(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=20))


if __name__ == '__main__':
    main()
