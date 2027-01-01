"""Post-process engine for Diamond Sparkle Studio. No Blender imports.
The engine operates on display-referred RGB PNG arrays, not HDR radiance.
"""
import math
import numpy as np


def luma(rgb):
    return rgb[..., 0] * .2126 + rgb[..., 1] * .7152 + rgb[..., 2] * .0722


def saturation(rgb):
    hi = rgb.max(axis=2)
    lo = rgb.min(axis=2)
    return (hi - lo) / np.maximum(hi, .0001)


def _box_mean(binary, radius):
    """Fast 2D moving mean using NumPy only (no scipy/cv2 needed)."""
    r = max(1, int(radius))
    padded = np.pad(binary, ((r, r), (r, r)), mode='constant')
    total = np.pad(padded, ((1, 0), (1, 0)), mode='constant').cumsum(0).cumsum(1)
    k = 2*r + 1
    return (total[k:, k:] - total[:-k, k:] - total[k:, :-k] + total[:-k, :-k]) / (k*k)


def _auto_stone_region(rgb):
    """Find dominant compact neutral jewel area, reject isolated white metal highlights.

    The heuristic fits a soft oval to a dense region of white and gray pixels.
    It works well for a prominent round gemstone. For other cuts, multiple
    stones, or transparent backgrounds, users should provide exact PNG masks.
    """
    h, w = rgb.shape[:2]
    y = luma(rgb)
    sat = saturation(rgb)
    # Dense white/neutral facets vs thin long strips on a gold band.
    binary = ((y > .47) & (sat < .45)).astype(np.float32)
    if binary.sum() < max(35, h*w*.001):
        return None
    r = max(4, int(min(h,w)*.032))
    density = _box_mean(binary, r)
    weights = np.clip((density - .14) / .36, 0., 1.) ** 3
    mass = float(weights.sum())
    if mass < max(8., h*w*.001):
        return None
    yy, xx = np.indices((h, w), dtype=np.float32)
    cx = float((weights*xx).sum()/mass)
    cy = float((weights*yy).sum()/mass)
    sx = float(np.sqrt(max(1., (weights*(xx-cx)**2).sum()/mass)))
    sy = float(np.sqrt(max(1., (weights*(yy-cy)**2).sum()/mass)))
    rx = float(np.clip(2.2*sx, min(h,w)*.08, w*.43))
    ry = float(np.clip(2.2*sy, min(h,w)*.08, h*.43))
    d = np.sqrt(((xx-cx)/rx)**2 + ((yy-cy)/ry)**2)
    edge = np.clip((1.10 - d)/.17, 0., 1.)
    return edge.astype(np.float32)


def region_maps(rgb, manual_d=None, manual_g=None):
    """Approximate masks; exact PNG masks are recommended for multiple stones."""
    Y = luma(rgb)
    S = saturation(rgb)
    r, g, b = (rgb[..., i] for i in range(3))
    neutral = np.clip((.67 - S) / .55, 0, 1)
    diamond = neutral * np.clip((Y - .12) / .32, 0, 1)
    stone_zone = None
    if manual_d is None:
        stone_zone = _auto_stone_region(rgb)
        if stone_zone is not None:
            diamond *= stone_zone
    # Exclude obvious red background and cool gray stone from gold.
    warm = np.clip((r - b) * 2.2, 0, 1)
    yellowish = np.clip((g - b) * 3.3, 0, 1)
    red_exclusion = np.clip(g / np.maximum(r, .001) * 2.2, 0, 1)
    gold = warm * (.35 + .65 * yellowish) * red_exclusion
    gold *= np.clip((Y - .12) / .30, 0, 1)
    if manual_d is not None:
        diamond = np.clip(manual_d, 0, 1)
    if manual_g is not None:
        gold = np.clip(manual_g, 0, 1)
    elif stone_zone is not None:
        gold *= 1.0 - stone_zone * .84
    return diamond.astype(np.float32), gold.astype(np.float32)


def select_peaks(score, threshold, spacing, limit):
    """Vectorized grid local-maximum extraction with distance suppression."""
    h, w = score.shape
    cell = max(5, int(spacing * .65))
    ph = (cell - h % cell) % cell
    pw = (cell - w % cell) % cell
    padded = np.pad(score, ((0, ph), (0, pw)), mode='constant')
    blocks = padded.reshape((padded.shape[0] // cell, cell, padded.shape[1] // cell, cell))
    blocks = blocks.transpose(0, 2, 1, 3).reshape((-1, cell * cell))
    maximum = blocks.max(axis=1)
    order = np.flatnonzero(maximum >= threshold)
    if len(order) == 0:
        return []
    order = order[np.argsort(maximum[order])[::-1]]
    # enough for non-max suppression; avoids scanning huge lists
    order = order[:max(limit * 18, 120)]
    best = blocks[order].argmax(axis=1)
    block_cols = padded.shape[1] // cell
    ys = (order // block_cols) * cell + best // cell
    xs = (order % block_cols) * cell + best % cell
    chosen = []
    mind2 = float(spacing * spacing)
    for pos, x, y in zip(order, xs, ys):
        x, y = int(x), int(y)
        if x >= w or y >= h:
            continue
        if any((x - px) ** 2 + (y - py) ** 2 < mind2 for _, px, py in chosen):
            continue
        chosen.append((float(maximum[pos]), x, y))
        if len(chosen) >= limit:
            break
    return chosen


def color_for(kind, rgb, x, y, cfg, event_id):
    base = np.array(cfg['diamond_color' if kind == 'DIAMOND' else 'gold_color'], dtype=np.float32)
    mode = cfg['color_mode']
    source = np.array(rgb[y, x], dtype=np.float32)
    if source.max() > .0001:
        source = source / source.max()
    else:
        source = np.ones(3, dtype=np.float32)
    if mode == 'SOURCE':
        color = source
    elif mode == 'BLEND':
        t = cfg['source_mix']
        color = base * (1 - t) + source * t
    elif mode == 'PRISM':
        # Fully editable palette, individual colors may be disabled.
        # Color stays stable for the life of each tracked highlight event.
        palette = cfg.get('palette_colors', [])
        if not palette:
            palette = [(1., 1., 1.)]
        selected = np.array(palette[(event_id + cfg['seed']) % len(palette)], dtype=np.float32)
        blend = float(cfg.get('palette_source_mix', .35))
        color = selected * (1. - blend) + source * blend
    else:
        color = base
    return np.clip(color, 0, 1)


def _circle_glow(overlay, x, y, radius, strength, color):
    h, w, _ = overlay.shape
    r = int(max(2, math.ceil(radius * 2.2)))
    x0, x1 = max(0, x-r), min(w, x+r+1)
    y0, y1 = max(0, y-r), min(h, y+r+1)
    if x1 <= x0 or y1 <= y0:
        return
    yy = np.arange(y0, y1, dtype=np.float32)[:, None] - y
    xx = np.arange(x0, x1, dtype=np.float32)[None, :] - x
    g = np.exp(-(xx * xx + yy * yy) / (2 * max(.8, radius) ** 2))
    overlay[y0:y1, x0:x1] += g[..., None] * (np.array(color)[None, None, :] * strength)


def _line_ray(overlay, x, y, dx, dy, length, strength, color, sharpness):
    h, w, _ = overlay.shape
    # sharply tapered short rays, width follows sharpness slider
    linewidth = 1.4 - .9 * sharpness
    steps = max(2, int(math.ceil(length)))
    for i in range(1, steps + 1):
        t = i / steps
        # Earlier formula divided by all sample steps, making short rays
        # nearly invisible in a 480px preview. This uses a bounded per-pixel
        # tapered intensity while screen blending prevents overexposure.
        val = strength * (1-t)**1.65 * (0.40 + 0.25 * sharpness)
        for sign in (-1, 1):
            px = int(round(x + sign * dx * length * t))
            py = int(round(y + sign * dy * length * t))
            if not (0 <= px < w and 0 <= py < h):
                continue
            overlay[py, px, :] += val * np.array(color)
            if linewidth > .8:
                if 0 <= px + 1 < w:
                    overlay[py, px + 1] += val * .22 * np.array(color)
                if 0 <= py + 1 < h:
                    overlay[py + 1, px] += val * .22 * np.array(color)


def _elliptical_glow(overlay, x, y, rx, ry, angle, strength, color):
    """Broad axis-rotated Gaussian. Creates soft photographic flash without ray arms."""
    h, w = overlay.shape[:2]
    rx = max(.8, float(rx)); ry = max(.8, float(ry))
    radius = int(math.ceil(3.2 * max(rx, ry)))
    x0, x1 = max(0, x-radius), min(w, x+radius+1)
    y0, y1 = max(0, y-radius), min(h, y+radius+1)
    if x1 <= x0 or y1 <= y0:
        return
    yy = np.arange(y0, y1, dtype=np.float32)[:, None] - y
    xx = np.arange(x0, x1, dtype=np.float32)[None, :] - x
    co, si = math.cos(angle), math.sin(angle)
    u = xx*co + yy*si
    v = -xx*si + yy*co
    g = np.exp(-.5 * ((u/rx)**2 + (v/ry)**2))
    overlay[y0:y1, x0:x1] += g[..., None] * (np.asarray(color, dtype=np.float32) * float(strength))


def draw_sparkle(overlay, x, y, kind, strength, color, cfg, event_id=0):
    sharp = cfg['sharpness']
    softness = cfg['softness']
    if kind == 'DIAMOND':
        length = cfg['diamond_ray_length']
        core = cfg['diamond_core']
    else:
        length = cfg['gold_ray_length']
        core = cfg['gold_core']

    mode = cfg.get('flash_shape', 'STAR')
    glow_scale = float(cfg.get('glow_size', 1.0))
    halo_strength = float(cfg.get('halo_strength', .5))
    if mode in ('SOFT', 'ELLIPSE'):
        # Only blurred flash energy: zero ray kernels. A tracked highlight
        # brightens with an elliptical, photographic bloom, not a star flare.
        radius = max(.8, core * glow_scale)
        angle = (event_id % 24) * math.pi / 12.0
        elongation = 1.0 if mode == 'SOFT' else float(cfg.get('ellipse_ratio', 1.7))
        _elliptical_glow(overlay, x, y, radius * (.56 + .26*softness),
                         radius * (.56 + .26*softness) / elongation,
                         angle, strength * (.86 + .14*sharp), color)
        _elliptical_glow(overlay, x, y, radius * (1.25 + 1.9*softness),
                         radius * (1.25 + 1.9*softness) / elongation,
                         angle, strength * halo_strength * (.24 + .37*softness), color)
        # Local bright nucleus; small enough to blend into an existing facet.
        _circle_glow(overlay, x, y, max(.75, core * .38),
                     strength * (.18 + .22*sharp), color)
        return

    # Legacy pronged star style remains available only by explicit choice.
    length *= (.84 + .24 * sharp)
    _circle_glow(overlay, x, y, max(1., core * (1.45 - .75 * sharp)), strength * .90, color)
    if softness > 0:
        _circle_glow(overlay, x, y, max(2., core * (1.8 + 1.8 * softness)),
                     strength * softness * .30 * halo_strength, color)
    directions = [(1.,0.,1.), (0.,1.,1.), (.707,.707,.47), (.707,-.707,.47)]
    for dx, dy, weight in directions[:cfg['ray_count']]:
        _line_ray(overlay, x, y, dx, dy, length * (1. if weight == 1 else .72),
                  strength * weight * (.5 + .5*sharp), color, sharp)


def scene_gain_and_floor(lum, area_mask, cfg):
    vals = lum[area_mask > .2]
    if vals.size < 20:
        vals = lum.reshape(-1)
    if vals.size == 0:
        return 1.0, cfg['base_threshold']
    high = float(np.percentile(vals, 98.))
    mode = cfg['adapt_mode']
    if mode == 'DARK':
        target = .55
    elif mode == 'BRIGHT':
        target = .90
    elif mode == 'AUTO':
        target = .72
    else:
        target = high
    gain = np.clip(target / max(high, .08), .55, 2.0)
    gain = 1.0 + (gain - 1.0) * cfg['adapt_strength']
    floor = cfg['base_threshold']
    if mode in {'AUTO', 'DARK', 'BRIGHT'}:
        floor = min(floor, max(.06, high * (.68 if mode == 'DARK' else .75)))
    return float(gain), float(floor)


class SparkleTracker:
    """Tracks bright spots and emits brief stable pulses, rather than random per-frame stars."""
    def __init__(self, settings):
        self.cfg = dict(settings)
        self.events = {}
        self.next_id = 1
        self.frame_idx = -1
        self.last_flash_count = 0
        self.total_flash_count = 0
        self.last_emitted_points = []
        self.last_global_flash = -99999

    def _track_kind(self, kind, peaks):
        cfg = self.cfg
        matched = set()
        output = []
        max_dist_sq = (cfg['min_distance'] * 1.1)**2
        for peak, x, y in peaks:
            best_id, best_dist = None, max_dist_sq
            for tid, tr in self.events.items():
                if tr['kind'] != kind or tid in matched:
                    continue
                if self.frame_idx - tr['last_seen'] > 2:
                    continue
                d2 = (x-tr['x'])**2 + (y-tr['y'])**2
                if d2 < best_dist:
                    best_dist = d2
                    best_id = tid
            is_new = best_id is None
            if is_new:
                tid = self.next_id
                self.next_id += 1
                tr = dict(kind=kind, x=x, y=y, score=peak, prev_score=peak,
                          last_seen=self.frame_idx, last_flash=-99999, start=-99999,
                          intensity=0.)
                self.events[tid] = tr
            else:
                tid = best_id
                tr = self.events[tid]
            matched.add(tid)
            previous = tr['score']
            tr['x'] = round(tr['x']*.25 + x*.75)
            tr['y'] = round(tr['y']*.25 + y*.75)
            tr['prev_score'] = previous
            tr['score'] = peak
            tr['last_seen'] = self.frame_idx

            rising = peak - previous >= cfg['rise_sensitivity']
            can_start = self.frame_idx - tr['last_flash'] >= cfg['cooldown_frames']
            # Deterministic activation decision per event, not random per frame.
            prob = cfg['activation']
            hashval = ((tid*1301081 + self.frame_idx*1597334677 + cfg['seed']*1009) & 0xFFFFFFFF)
            rand01 = (hashval % 100000) / 100000.0
            if can_start and (is_new or rising) and rand01 < prob:
                tr['start'] = self.frame_idx
                tr['last_flash'] = self.frame_idx
                tr['intensity'] = cfg['strength'] * np.clip(peak*.8 + .35, .25, 1.2)
                self.last_flash_count += 1
                self.total_flash_count += 1
                self.last_global_flash = self.frame_idx

            age = self.frame_idx - tr['start']
            duration = cfg['duration_frames']
            if 0 <= age < duration:
                # Fast onset, eased decay; stable spatial position and color.
                pulse = (1.0 - age / duration)**1.4
                output.append((kind, tr['x'], tr['y'], float(tr['intensity']*pulse), tid))
        stale = [tid for tid,t in self.events.items()
                 if self.frame_idx - t['last_seen'] > max(3, cfg['duration_frames']+1)]
        for tid in stale:
            del self.events[tid]
        return output

    def process(self, rgba, manual_d=None, manual_g=None):
        self.frame_idx += 1
        cfg = self.cfg
        self.last_flash_count = 0
        self.last_emitted_points = []
        base = rgba[..., :3].astype(np.float32)
        alpha = rgba[..., 3:4].astype(np.float32)
        lum = luma(base)
        dm, gm = region_maps(base, manual_d, manual_g)
        modes = (['DIAMOND', 'GOLD'] if cfg['target_mode'] == 'BOTH' else [cfg['target_mode']])
        overlay = np.zeros_like(base, dtype=np.float32)
        for kind in modes:
            mask = dm if kind == 'DIAMOND' else gm
            gain, floor = scene_gain_and_floor(lum, mask, cfg)
            # allow region masks with graded edges; fail-safe threshold inside region
            score = lum * mask
            eligible = score[mask > .2]
            if eligible.size < 5:
                peaks = []
            else:
                dynamic = float(np.percentile(eligible, cfg['highlight_percentile']))
                cutoff = max(floor * .60, dynamic * .97)
                peaks = select_peaks(score, cutoff, cfg['min_distance'], cfg['max_sparkles'] * 3)
                peaks = [(p,x,y) for p,x,y in peaks if mask[y,x] > .35 and lum[y,x] > floor]
                peaks = peaks[:cfg['max_sparkles']]
            flashes = self._track_kind(kind, peaks)
            # Assisted highlight pulse: if every local highlight is static,
            # occasionally create a brief accent at an EXISTING real highlight.
            # Keeps result visible without random flashes on empty background.
            if not flashes and peaks and self.frame_idx - self.last_global_flash >= max(5, cfg['cooldown_frames']):
                p, x, y = peaks[0]
                if mask[y, x] > .35 and lum[y, x] >= floor:
                    self.last_flash_count += 1
                    self.total_flash_count += 1
                    self.last_global_flash = self.frame_idx
                    self.next_id += 1
                    flashes = [(kind, x, y, float(cfg['strength'] * .82), self.next_id)]
            for kind_, x, y, intensity, tid in flashes:
                color = color_for(kind_, base, x, y, cfg, tid)
                draw_sparkle(overlay, x, y, kind_, intensity*gain, color, cfg, tid)
                self.last_emitted_points.append((kind_, x, y))
        # screen compositing in source PNG appearance space; preserves alpha exactly.
        out_rgb = 1.0 - (1.0 - base) * (1.0 - np.clip(overlay, 0, 1))
        return np.concatenate((np.clip(out_rgb, 0, 1), alpha), axis=2)
