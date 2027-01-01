"""Pure-Python per-frame PNG processor for Diamond Sparkle Octane Live.

No bpy access. A daemon worker starts BEFORE Octane renders an animation and
watches each expected Blender output path. As soon as a fresh, complete PNG is
present it processes the frame with the SAME engine used by the mini preview,
then atomically replaces that one PNG. Completed frames survive cancellation.

This module deliberately does not touch scene state, render settings or Octane.
"""
from __future__ import annotations

import os
import time
import uuid
import threading
import traceback
import re
from pathlib import Path

import numpy as np
from . import engine, pngio

_PNG_TAIL = b'\x00\x00\x00\x00IEND\xaeB`\x82'


def fingerprint(filename):
    try:
        stat = os.stat(filename)
        return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except (OSError, ValueError):
        return None


def png_header(path):
    import struct
    with open(path, 'rb') as f:
        head = f.read(29)
    if len(head) < 29 or head[:8] != b'\x89PNG\r\n\x1a\n' or head[12:16] != b'IHDR':
        raise ValueError('Invalid PNG header')
    width, height, depth, mode = struct.unpack('>IIBB', head[16:26])
    if not (0 < width < 100000 and 0 < height < 100000 and depth in (8, 16)):
        raise ValueError('Unsupported PNG dimensions/bit-depth')
    return width, height, depth, mode


def complete_png(path):
    """Fast cheap completion check: PNG signature, IHDR and terminal IEND.

    full CRC validation is performed by pngio when actually decoding.
    """
    try:
        png_header(path)
        with open(path, 'rb') as f:
            f.seek(-len(_PNG_TAIL), os.SEEK_END)
            return f.read(len(_PNG_TAIL)) == _PNG_TAIL
    except (OSError, ValueError):
        return False


def _write_png16(path, rgba):
    # Keep native 16-bit samples, not a Pillow 8-bit conversion.
    import struct
    import zlib
    h, w = rgba.shape[:2]
    rgba16 = np.rint(np.clip(rgba, 0., 1.) * 65535).astype('>u2')

    def chunk(tag, payload):
        return (struct.pack('>I', len(payload)) + tag + payload +
                struct.pack('>I', zlib.crc32(tag + payload) & 0xffffffff))

    meta = struct.pack('>IIBBBBB', w, h, 16, 6, 0, 0, 0)
    with open(path, 'wb') as out:
        out.write(b'\x89PNG\r\n\x1a\n')
        out.write(chunk(b'IHDR', meta))
        compressor = zlib.compressobj(level=2)
        parts = []
        for y in range(h):
            b = compressor.compress(b'\x00' + rgba16[y].tobytes())
            if b:
                parts.append(b)
        parts.append(compressor.flush())
        out.write(chunk(b'IDAT', b''.join(parts)))
        out.write(chunk(b'IEND', b''))


def process_one(path, tracker):
    """Return (new_flashes, changed_image), replacing only a successful frame.

    PNG dimensions/depth/alpha preserved. No frame replacement on failure or
    when no visible flashes were actually generated. Atomic replace is in the
    same filesystem as the source so there is never a half-written final PNG.
    """
    original_shape = png_header(path)
    w, h, depth, mode = original_shape
    input_pixels = pngio._read_png_stdlib(path) if depth == 16 else pngio.load_png(path)
    output_pixels = tracker.process(input_pixels)
    flashes = int(tracker.last_flash_count)
    changed = bool(flashes or np.max(np.abs(output_pixels[..., :3] - input_pixels[..., :3])) > .003)
    if not changed:
        return flashes, False
    dest = Path(path)
    # Hidden temporary FILE (not a second output directory).
    tmp = dest.with_name('._octane_sparkle_' + uuid.uuid4().hex + '.png')
    try:
        if depth == 16:
            _write_png16(str(tmp), output_pixels)
        else:
            pngio.save_png(str(tmp), output_pixels)
        ww, hh, dd, _ = png_header(tmp)
        if (ww, hh, dd) != (w, h, depth) or not complete_png(tmp):
            raise RuntimeError('Processed PNG did not preserve resolution/bit depth')
        # Processed data is COMPLETE; source remains intact until here.
        os.replace(str(tmp), str(dest))
        return flashes, True
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _find_actual_path(job, expected, original):
    """Return a complete fresh PNG for this frame, allowing an Octane prefix.

    Some Octane builds write the same frame number with a different prefix
    from Blender's render.frame_path().  We never pick a file that was present
    and unchanged when the render started, and never leave the Output folder.
    """
    candidates = [expected]
    stem = Path(expected).stem
    match = re.search(r'(\d+)$', stem)
    if match:
        number = int(match.group(1))
        suffix = f'{number:04d}.png'
        directory = os.path.dirname(expected)
        try:
            with os.scandir(directory) as it:
                for item in it:
                    if not item.is_file() or not item.name.lower().endswith(suffix):
                        continue
                    path = os.path.join(directory, item.name)
                    if path != expected:
                        candidates.append(path)
        except OSError:
            pass
    for path in candidates:
        current = fingerprint(path)
        initial = original if path == expected else job['initial_files'].get(path)
        fresh = current is not None and current != initial and current[0] > 32
        # Prevent processing stale unrelated files from old animations.
        if fresh and initial is None and not job.get('allow_existing') and current[1] < job['started_ns'] - 2_000_000_000:
            continue
        if fresh and complete_png(path):
            return path, current
    return None, None


def _wait_fresh(job, expected, initial, position):
    """Wait for a complete, stable, newly written PNG. Return actual path."""
    last_path = None
    last_fingerprint = None
    stable_start = None
    last_status = 0.
    while not job['stop'].is_set():
        path, state = _find_actual_path(job, expected, initial)
        now = time.monotonic()
        if path is not None:
            if path != last_path or state != last_fingerprint:
                last_path = path
                last_fingerprint = state
                stable_start = now
            elif stable_start is not None and now - stable_start >= .5:
                return path
        else:
            last_path = last_fingerprint = stable_start = None
            if now - last_status >= 5.0:
                with job['lock']:
                    job['status'] = (f'v1.3 WATCH: waiting {position}/{len(job["paths"])} ' +
                                     f'{os.path.basename(expected)} in {os.path.dirname(expected)}')
                last_status = now
        with job['lock']:
            finished = job.get('finished_at')
            cancelled = job.get('cancelled', False)
        if path is None and finished is not None and now - finished > (3.0 if cancelled else 15.0):
            return None
        event = job.get('written_event')
        if event is None:
            time.sleep(.18)
        else:
            event.wait(.18)
            event.clear()
    return None


def process_stream(job):
    """Worker runs independently of Blender UI and render callbacks."""
    try:
        tracker = engine.SparkleTracker(job['config'])
        paths = job['paths']
        for ix, expected in enumerate(paths):
            actual = _wait_fresh(job, expected, job['initial'].get(expected), ix + 1)
            if actual is None:
                with job['lock']:
                    job['failed'].append((expected, 'Frame not found after render stopped/finished; check Output path'))
                    job['status'] = f'WARNING: missing PNG {os.path.basename(expected)}. Check Blender Output path.'
                break
            success = False
            errors = []
            for attempt in range(4):
                try:
                    flashes, changed = process_one(actual, tracker)
                    success = True
                    with job['lock']:
                        job['processed'] += 1
                        job['flashes'] += flashes
                        job['changed'] += int(changed)
                        job['last_path'] = actual
                        job['status'] = (f'v1.3 BAKE {job["processed"]}/{len(paths)}: ' +
                                         f'{flashes} flash events; file {os.path.basename(actual)}')
                        status = job['status']
                    print('[Octane Sparkle v1.3] ' + status, flush=True)
                    break
                except (OSError, RuntimeError, ValueError, IndexError, zlib_error()) as exc:
                    errors.append(repr(exc))
                    if attempt < 3:
                        time.sleep(.5)
            if not success:
                with job['lock']:
                    job['failed'].append((actual, '; '.join(errors)[-500:]))
                    job['status'] = 'ERROR: ' + os.path.basename(actual) + ': ' + '; '.join(errors)[-170:]
            if job['stop'].is_set():
                break
        with job['lock']:
            previous = job['status']
            job['status'] = (f'v1.3 DONE: {job["processed"]}/{len(paths)} checked; ' +
                             f'{job["changed"]} PNGs changed; ' +
                             f'{job["flashes"]} sparkle events; {len(job["failed"])} errors.')
        print('[Octane Sparkle v1.3] ' + previous, flush=True)
        print('[Octane Sparkle v1.3] ' + job['status'], flush=True)
    except Exception:
        with job['lock']:
            job['failed'].append(('WORKER', traceback.format_exc()[-2000:]))
            job['status'] = 'ERROR: worker failed: ' + str(job['failed'][-1][1])[-150:]
        print('[Octane Sparkle v1.3] ' + job['status'], flush=True)
    finally:
        with job['lock']:
            job['done'] = True


def zlib_error():
    import zlib
    return zlib.error


def new_job(paths, config, scene_name):
    # Snapshot all PNG entries in the output directory before starting.
    # This protects existing renders when Octane uses a different filename
    # prefix from the Blender API's expected frame_path().
    entries = {}
    for folder in {os.path.dirname(p) for p in paths}:
        try:
            with os.scandir(folder) as it:
                for entry in it:
                    if entry.is_file() and entry.name.lower().endswith('.png'):
                        entries[entry.path] = fingerprint(entry.path)
        except OSError:
            pass
    return {
        'paths': list(paths),
        'initial': {path: fingerprint(path) for path in paths},
        'initial_files': entries,
        'allow_existing': False,
        'started_ns': time.time_ns(),
        'config': config,
        'scene_name': scene_name,
        'stop': threading.Event(),
        'written_event': threading.Event(),
        'lock': threading.Lock(),
        'finished_at': None,
        'cancelled': False,
        'processed': 0,
        'changed': 0,
        'flashes': 0,
        'failed': [],
        'last_path': '',
        'status': f'v1.3 waiting for first PNG: {paths[0] if paths else "none"}',
        'done': False,
    }
