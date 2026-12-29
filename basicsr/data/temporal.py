"""Fixed training windows with optional random temporal crops per batch."""

import random


def frame_range(num_frame):
    """Accept a positive length or an inclusive [min, max] range (min >= 2)."""
    if isinstance(num_frame, int) and not isinstance(num_frame, bool) and num_frame > 0:
        return num_frame, num_frame
    if (isinstance(num_frame, (list, tuple)) and len(num_frame) == 2
            and all(isinstance(n, int) and not isinstance(n, bool) for n in num_frame)
            and 2 <= num_frame[0] <= num_frame[1]):
        return tuple(num_frame)
    raise ValueError('num_frame must be a positive integer or [min, max] with 2 <= min <= max')


def temporal_collate(samples, num_frame):
    """Crop paired windows before stacking; all samples use the same random T.

    Datasets read max frames first, so only windows fitting max are eligible.
    Keep this module-level function picklable for Windows DataLoader workers.
    """
    from torch.utils.data import default_collate

    minimum, maximum = frame_range(num_frame)
    length = random.randint(minimum, maximum)
    cropped = []
    for sample in samples:
        start = random.randint(0, maximum - length)
        sample = dict(sample)
        for key in ('lq', 'gt'):
            if sample[key].shape[0] != maximum:
                raise ValueError(f'{key} must contain {maximum} frames before temporal cropping')
            sample[key] = sample[key][start:start + length]
        cropped.append(sample)
    return default_collate(cropped)
