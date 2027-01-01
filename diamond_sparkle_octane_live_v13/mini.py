"""Low-resolution sequential PNG preview helpers, independent from Blender.

The actual Blender UI/player is implemented in __init__.py. This module
uses the same sparkle tracker as the full-resolution PNG processor.
"""
import numpy as np
from . import engine, pngio


def resize_rgba(src, width, height):
    """Bilinear resize without any optional dependency beyond numpy.

    For PNG preview, operations are in the displayed RGB domain. This is only
    a low-resolution preview, not an EXR/linear-light re-render.
    """
    h, w = src.shape[:2]
    if h == height and w == width:
        return src.copy()
    xs = (np.arange(width, dtype=np.float32) + .5) * w / width - .5
    ys = (np.arange(height, dtype=np.float32) + .5) * h / height - .5
    xs = np.maximum(0, np.minimum(xs, w - 1))
    ys = np.maximum(0, np.minimum(ys, h - 1))
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = (xs - x0)[None, :, None]
    ty = (ys - y0)[:, None, None]
    top = src[y0[:, None], x0[None, :]] * (1 - tx) + src[y0[:, None], x1[None, :]] * tx
    bottom = src[y1[:, None], x0[None, :]] * (1 - tx) + src[y1[:, None], x1[None, :]] * tx
    return np.clip(top * (1 - ty) + bottom * ty, 0, 1).astype(np.float32)


def preview_size(width, height, max_side):
    scale = min(1.0, float(max_side) / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale)), scale


def scale_effect_settings(cfg, scale, frame_step=1, emphasis=1.0):
    """Lengths are authored in full output pixels; scale them for preview."""
    new = dict(cfg)
    # Preserve relative size between preview and final image.
    for key in ('diamond_ray_length', 'gold_ray_length',
                'diamond_core', 'gold_core', 'min_distance'):
        # In a thumbnail, 18 final pixels might become only 3-4 pixels.
        # Preserve a small visible floor so mini playback remains readable.
        # The final PNG sequence always uses the original full-size values.
        if key in ('diamond_ray_length', 'gold_ray_length'):
            # At 480px preview 5px rays are effectively invisible in a docked editor.
            lower = 12.0
        elif key == 'min_distance':
            lower = 5.0
        elif key in ('diamond_core', 'gold_core'):
            lower = 2.5
        else:
            lower = 7.0
        value = max(lower, cfg[key] * scale)
        # Only preview visibility, not final sequence. Multiplying *after*
        # minimum matters: otherwise the slider can appear to do nothing.
        if key in ('diamond_ray_length', 'gold_ray_length', 'diamond_core', 'gold_core'):
            value *= emphasis
        new[key] = value
    new['duration_frames'] = max(1, round(cfg['duration_frames'] / max(1, frame_step)))
    new['cooldown_frames'] = max(1, round(cfg['cooldown_frames'] / max(1, frame_step)))
    return new


def make_preview_sequence(input_paths, output_paths, cfg,
                          max_side=480, mask_loader=None, nominal_scale=1.0):
    """Process ordered frames with one tracker (keeps temporal flashes).

    input_paths are draft-size PNGs or prior downscaled PNGs; nominal_scale
    is the scale relative to the intended final render resolution.
    """
    tracker = engine.SparkleTracker(scale_effect_settings(cfg, nominal_scale))
    if len(input_paths) != len(output_paths):
        raise ValueError('Input/output frame count differs')
    for i, (src, dst) in enumerate(zip(input_paths, output_paths)):
        rgba = pngio.load_png(src)
        dmask = gmask = None
        if mask_loader is not None:
            dmask, gmask = mask_loader(i, src, rgba)
        result = tracker.process(rgba, dmask, gmask)
        pngio.save_png(dst, result)
    return len(output_paths)
