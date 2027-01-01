"""Diamond Sparkle Studio 2.1

Blender 5.2+ add-on for PNG sparkle postprocessing with a stable animated
Image Editor preview. This add-on does NOT hook into HDRI/world/light/Octane.

There are NO modal render timers. The quick-draft operator uses Blender's
normal animation renderer synchronously, verifies written PNGs, restores
scene render state in finally, and then postprocesses the PNGs.
"""

bl_info = {
    "name": "Octane Live - Color Preview",
    "author": "OpenAI",
    "version": (1, 2, 0),
    "blender": (5, 0, 0),
    "location": "Image Editor > Sidebar > Diamond Sparkle; View3D > Sidebar > Diamond Sparkle",
    "description": "Short motion-tracked sparkles on PNG sequences; animated preview and non-destructive output",
    "category": "Compositing",
}

import os
import re
import time
import json
import uuid
import tempfile
import traceback
from contextlib import contextmanager


import bpy
from bpy.types import Operator, Panel, PropertyGroup
from bpy.props import (StringProperty, BoolProperty, IntProperty, FloatProperty,
                       FloatVectorProperty, EnumProperty, PointerProperty)

try:
    import numpy as np
    from . import engine, pngio, mini
    CORE_ERROR = ''
except Exception as err:
    np = None
    CORE_ERROR = str(err)

# No renderer/background process is held by this global state.
_SESSIONS = {}  # scene.as_pointer() -> {before, after, original, player, before_buffers, after_buffers, ...}
_REBUILD_DEADLINES = {}
_UNREGISTERING = False
_PLAYER_PROPERTY_CHANGE = False
_AREA_RESTORE = {}  # Blender area id -> (area, original editor type, ui_type)



def _err(text, exc=None):
    print('[DSSOLC] ' + text)
    if exc is not None:
        traceback.print_exc()


def _scene_id(scene):
    return scene.as_pointer()


def _natural(filename):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', os.path.basename(filename))]


def _png_files(folder):
    folder = bpy.path.abspath(folder) if folder else ''
    if not folder or not os.path.isdir(folder):
        return []
    return sorted([os.path.join(folder, x) for x in os.listdir(folder)
                   if x.lower().endswith('.png') and os.path.isfile(os.path.join(folder, x))], key=_natural)


def _cache_root(scene):
    cfg = scene.dssolc
    if cfg.cache_dir and (not cfg.cache_dir.startswith('//') or bpy.data.filepath):
        root = os.path.realpath(bpy.path.abspath(cfg.cache_dir))
    else:
        root = os.path.realpath(os.path.join(tempfile.gettempdir(), 'DiamondSparkleStudio2'))
    if root in ('', os.path.abspath(os.sep)):
        raise RuntimeError('Choose a safe cache directory')
    root = os.path.join(root, re.sub(r'[^a-zA-Z0-9_-]', '_', scene.name))
    os.makedirs(root, exist_ok=True)
    return root


def _new_run(scene):
    folder = os.path.join(_cache_root(scene), 'run_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
    src, fx = os.path.join(folder, 'raw'), os.path.join(folder, 'fx')
    os.makedirs(src)
    os.makedirs(fx)
    return folder, src, fx


def _check_core():
    if CORE_ERROR or np is None:
        raise RuntimeError('NumPy/engine unavailable in this Blender Python: ' + CORE_ERROR)


def _engine_cfg(p, scale=1.0, preview=False):
    # Authored lengths are in pixels of a 1080-pixel-wide FINAL output.
    # IMPORTANT: preview must match the final render visually, so the same
    # relative size scaling is used in both modes. Preview Visibility may
    # boost ONLY brightness/intensity, never core/glow/ray sizes.
    s = max(.10, float(scale))
    return dict(
        target_mode=p.target_mode,
        strength=p.intensity * (p.preview_visibility if preview else 1.),
        max_sparkles=p.max_flashes,
        highlight_percentile=p.selectivity,
        base_threshold=p.min_brightness,
        min_distance=max(7, int(p.spacing * max(.40, s))),
        activation=p.activation,
        rise_sensitivity=p.rise_sensitivity,
        duration_frames=p.duration,
        cooldown_frames=p.cooldown,
        ray_count=p.ray_count,
        diamond_ray_length=max(3., p.diamond_ray_length * s),
        gold_ray_length=max(3., p.gold_ray_length * s),
        diamond_core=max(1., p.diamond_core * s),
        gold_core=max(1., p.gold_core * s),
        sharpness=p.sharpness,
        softness=p.softness,
        diamond_color=list(p.diamond_color),
        gold_color=list(p.gold_color),
        color_mode=p.color_mode,
        palette_source_mix=p.palette_source_mix,
        palette_colors=[list(getattr(p, 'pal_' + key)) for key in ('white','yellow','blue','purple','orange','lime')
                        if getattr(p, 'enable_' + key)],
        flash_shape=p.flash_shape,
        glow_size=p.glow_size,
        halo_strength=p.halo_strength,
        ellipse_ratio=p.ellipse_ratio,
        source_mix=p.source_mix,
        adapt_mode=p.adapt_mode,
        adapt_strength=p.adapt_strength,
        seed=p.seed,
    )


def _load_masks_for_file(p, path, rgb_size, miniature=False):
    if not p.use_masks:
        return None, None

    def read(directory, target):
        if not directory:
            raise RuntimeError('Choose ' + target + ' mask folder or disable masks')
        loc = os.path.join(bpy.path.abspath(directory), os.path.basename(path))
        if not os.path.isfile(loc):
            raise RuntimeError('Missing ' + target + ' mask for ' + os.path.basename(path))
        rgba = pngio.load_png(loc)
        channel = p.mask_channel
        if channel == 'ALPHA':
            value = rgba[..., 3]
        else:
            value = rgba[..., :3].max(axis=2)
            if channel == 'RGB_ALPHA':
                value = value * rgba[..., 3]
        if tuple(value.shape) != tuple(rgb_size):
            if not miniature:
                raise RuntimeError('Mask dimensions do not match ' + os.path.basename(path))
            channels = np.repeat(value[..., None], 4, axis=2)
            value = mini.resize_rgba(channels, rgb_size[1], rgb_size[0])[..., 0]
        return np.clip(value, 0, 1)

    stone = read(p.stone_mask_dir, 'stone') if p.target_mode in {'DIAMOND','BOTH'} else None
    gold = read(p.gold_mask_dir, 'gold') if p.target_mode in {'GOLD','BOTH'} else None
    return stone, gold


def _fx_sequence(scene, before, after, originals, scale=1.0, preview=True):
    _check_core()
    p = scene.dssolc
    if len(before) != len(after) or len(before) != len(originals) or not before:
        raise RuntimeError('PNG sequence has mismatched lengths')
    tracker = engine.SparkleTracker(_engine_cfg(p, scale, preview))
    diffs, points = [], 0
    for i, (src, dst, original) in enumerate(zip(before, after, originals)):
        rgba = pngio.load_png(src)
        masks = _load_masks_for_file(p, original, rgba.shape[:2], miniature=preview)
        result = tracker.process(rgba, *masks)
        # Preview-only diagnostic markers. They do not appear in exported PNGs.
        if preview and p.show_centers:
            h, w = result.shape[:2]
            radius = max(3, int(round(min(w,h) * .014)))
            for kind,x,y in tracker.last_emitted_points:
                y0,y1=max(0,y-radius),min(h,y+radius+1)
                x0,x1=max(0,x-radius),min(w,x+radius+1)
                yy,xx=np.ogrid[y0:y1,x0:x1]
                d=(xx-x)**2+(yy-y)**2
                ring=(d <= radius**2) & (d >= max(0,radius-2)**2)
                patch=result[y0:y1,x0:x1,:3]
                patch[ring]=(1., .12, .85)
        diffs.append(float(np.max(np.abs(result[..., :3] - rgba[..., :3]))))
        points += int(tracker.last_flash_count)
        pngio.save_png(dst, result)
    return {'events': points, 'visible_frames': sum(x > .022 for x in diffs), 'frames': len(before)}


def _write_manifest(path, original, before, after, scale, draft):
    obj = dict(schema=1, original=list(original), before=list(before), after=list(after),
               scale=float(scale), draft=bool(draft))
    partial = path + '.tmp'
    with open(partial, 'w', encoding='utf8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(partial, path)


def _read_manifest(path, require_fx=True):
    if not path or not os.path.isfile(path):
        raise RuntimeError('No saved mini preview found. Build or select PNGs first.')
    with open(path, encoding='utf8') as f:
        d = json.load(f)
    if d.get('schema') != 1:
        raise RuntimeError('Unsupported preview cache version')
    orig, before, after = (d.get(k) for k in ('original','before','after'))
    if not all(isinstance(x, list) for x in (orig,before,after)) or len(before)<2 or not(len(orig)==len(before)==len(after)):
        raise RuntimeError('Preview cache is incomplete')
    for path1 in before + (after if require_fx else []):
        if not os.path.isfile(path1):
            raise RuntimeError('Missing cached PNG: ' + path1)
    return d


def _find_editor(context):
    # Prefer an existing Image Editor in the current workspace. Do NOT change
    # any 3D Viewport into an image editor; user's jewelry workspace is sacred.
    if getattr(context, 'area', None) and context.area.type == 'IMAGE_EDITOR':
        return context.area
    win = getattr(context, 'window', None)
    if win is not None and win.screen:
        for area in win.screen.areas:
            if area.type == 'IMAGE_EDITOR':
                return area
    return None


def _reset_player(scene):
    sid = _scene_id(scene)
    state = _SESSIONS.pop(sid, None)
    if state:
        image = state.get('player')
        if image is not None and image.name in bpy.data.images:
            try:
                bpy.data.images.remove(image)
            except Exception:
                pass


def _load_buffers_for_paths(paths):
    buffers, wh = [], None
    for path in paths:
        im = bpy.data.images.load(path, check_existing=False)
        try:
            dimensions = (int(im.size[0]), int(im.size[1]))
            if wh is None:
                wh = dimensions
            if wh != dimensions or not min(wh):
                raise RuntimeError('Mini PNG images have different dimensions')
            array = np.empty(wh[0]*wh[1]*4, dtype=np.float32)
            im.pixels.foreach_get(array)
            buffers.append(array.astype(np.float16))
        finally:
            bpy.data.images.remove(im)
    return buffers, wh


def _set_player_frame(scene):
    global _PLAYER_PROPERTY_CHANGE
    st = _SESSIONS.get(_scene_id(scene))
    if st is None:
        return
    im = st['player']
    if im.name not in bpy.data.images:
        return
    i = min(max(0, st['index']), len(st['after_buffer'])-1)
    frame = st['after_buffer'][i] if st['show_effect'] else st['before_buffer'][i]
    im.pixels.foreach_set(frame.astype(np.float32))
    im.update()
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'IMAGE_EDITOR' and area.spaces.active.image is im:
                area.tag_redraw()
    try:
        _PLAYER_PROPERTY_CHANGE=True
        scene.dssolc.preview_position = i + 1
    finally:
        _PLAYER_PROPERTY_CHANGE=False


def _attach_editor(context, scene):
    st = _SESSIONS.get(_scene_id(scene))
    if not st:
        return False
    area = _find_editor(context)
    if area is None:
        scene.dssolc.status = 'Preview ready. Open an Image Editor to view, then press Open Preview.'
        return False
    area.spaces.active.image = st['player']
    _set_player_frame(scene)
    return True


def _open_player(context, scene, manifest):
    _check_core()
    data = _read_manifest(manifest)
    _reset_player(scene)
    before_buf, dims = _load_buffers_for_paths(data['before'])
    after_buf, dims2 = _load_buffers_for_paths(data['after'])
    if dims != dims2:
        raise RuntimeError('Processed PNG sizes differ from original PNG sizes')
    w,h = dims
    im = bpy.data.images.new('DSSOLC_STABLE_ANIMATED_PREVIEW', width=w, height=h, alpha=True, float_buffer=False)
    im['dssolc_owner'] = True
    _SESSIONS[_scene_id(scene)] = dict(
        player=im, original=data['original'], before=data['before'], after=data['after'],
        scale=data['scale'], before_buffer=before_buf, after_buffer=after_buf,
        index=0, playing=False, last_tick=time.monotonic(), show_effect=True,
        manifest=manifest)
    p=scene.dssolc
    p.manifest_path=manifest
    _save_last_pointer(scene,manifest)
    p.preview_position=1
    _attach_editor(context, scene)
    return len(after_buf)


def _play_timer():
    if _UNREGISTERING:
        return None
    now = time.monotonic()
    is_playing = False
    for sid, st in list(_SESSIONS.items()):
        if not st['playing']:
            continue
        is_playing=True
        scene = next((s for s in bpy.data.scenes if s.as_pointer()==sid), None)
        if scene is None:
            st['playing']=False
            continue
        if now-st['last_tick'] < 1.0/max(1,scene.dssolc.fps):
            continue
        ticks = max(1,int((now-st['last_tick'])*scene.dssolc.fps))
        st['index']=(st['index'] + min(ticks,len(st['after_buffer'])))%len(st['after_buffer'])
        st['last_tick']=now
        _set_player_frame(scene)
    return .020 if is_playing else None


def _on_scrub_position(self, context):
    if _PLAYER_PROPERTY_CHANGE or context is None:
        return
    scene = context.scene
    st = _SESSIONS.get(_scene_id(scene))
    if st is None:
        return
    st['playing']=False
    st['index']=min(len(st['after_buffer'])-1,max(0,self.preview_position-1))
    _set_player_frame(scene)


def _save_last_pointer(scene, manifest):
    path=os.path.join(_cache_root(scene), 'last_preview.json')
    temporary=path+'.tmp'
    with open(temporary, 'w', encoding='utf8') as f:
        json.dump({'manifest':manifest},f)
    os.replace(temporary,path)


def _resolve_manifest(scene):
    p=scene.dssolc.manifest_path
    if p and os.path.isfile(p):
        return p
    path=os.path.join(_cache_root(scene), 'last_preview.json')
    if os.path.isfile(path):
        with open(path,encoding='utf8') as f:
            cached=json.load(f).get('manifest','')
        if cached and os.path.isfile(cached):
            scene.dssolc.manifest_path=cached
            return cached
    raise RuntimeError('No cached mini preview. Build from scene or load an existing PNG sequence first.')


def _validate_scene(scene):
    if not scene.camera:
        raise RuntimeError('Set an active camera before Quick Draft')
    p=scene.dssolc
    frames = list(range(p.start_frame,scene.frame_end+1,p.every_n))[:p.preview_frames]
    if len(frames)<2:
        raise RuntimeError('Not enough timeline frames. Lower Start Frame or Every N-th Frame.')
    return frames


@contextmanager
def _temporary_render(scene, prefix, frames, max_side):
    r=scene.render
    old=dict(filepath=r.filepath, resolution_percentage=r.resolution_percentage,
             file_format=r.image_settings.file_format, color_mode=r.image_settings.color_mode,
             color_depth=r.image_settings.color_depth, extension=r.use_file_extension,
             frame_start=scene.frame_start,frame_end=scene.frame_end,
             frame_step=scene.frame_step,frame_current=scene.frame_current)
    try:
        original_w=max(1,round(r.resolution_x*r.resolution_percentage/100))
        original_h=max(1,round(r.resolution_y*r.resolution_percentage/100))
        fit_scale = min(1.0, max_side/max(original_w,original_h))
        absolute_percentage=max(1,min(100,round(r.resolution_percentage*fit_scale)))
        r.resolution_percentage = absolute_percentage
        r.filepath = prefix
        r.image_settings.file_format='PNG'
        r.image_settings.color_mode='RGBA'
        r.image_settings.color_depth='8'
        r.use_file_extension = True
        scene.frame_start, scene.frame_end, scene.frame_step = frames[0], frames[-1], frames[1]-frames[0]
        preview_w=max(1, round(original_w * fit_scale))
        # Return width-based authored-scale factor (1080px reference) so the
        # preview sparkle size matches the final full-resolution export.
        yield max(.10, preview_w / 1080.0)
    finally:
        # Entire render setup restored, including main timeline frame and path.
        try:
            scene.frame_start=old['frame_start']
            scene.frame_end=old['frame_end']
            scene.frame_step=old['frame_step']
            r.filepath=old['filepath']
            r.resolution_percentage=old['resolution_percentage']
            r.image_settings.file_format=old['file_format']
            r.image_settings.color_mode=old['color_mode']
            r.image_settings.color_depth=old['color_depth']
            r.use_file_extension=old['extension']
            scene.frame_set(old['frame_current'])
        except Exception as e:
            _err('WARNING: could not fully restore render settings: '+str(e))


def _make_from_existing(scene):
    p=scene.dssolc
    inputs = _png_files(p.png_input_dir)
    if not inputs:
        raise RuntimeError('Select PNG Input Folder with at least two PNGs')
    selected=inputs[max(0,p.start_frame-1)::p.every_n][:p.preview_frames]
    if len(selected)<2:
        raise RuntimeError('Need at least two PNGs in selected range')
    folder,raw_dir,fx_dir = _new_run(scene)
    before,after=[],[]
    scale=1.0
    for i, path in enumerate(selected):
        rgba=pngio.load_png(path)
        h,w=rgba.shape[:2]
        pw,ph,sc=mini.preview_size(w,h,p.max_preview_side)
        mini_rgba=mini.resize_rgba(rgba,pw,ph)
        dst=os.path.join(raw_dir, f'frame_{i+1:04d}.png')
        pngio.save_png(dst,mini_rgba)
        before.append(dst)
        after.append(os.path.join(fx_dir,f'fx_{i+1:04d}.png'))
        # Use the PREVIEW WIDTH relative to the authored 1080px reference so
        # mini preview and full-resolution render have matching sparkle size.
        scale = max(.10, pw / 1080.0)
    stats=_fx_sequence(scene,before,after,selected,scale=scale,preview=True)
    manifest=os.path.join(folder,'preview.json')
    _write_manifest(manifest,selected,before,after,scale,draft=False)
    return manifest, stats


def _make_from_scene(scene):
    frames=_validate_scene(scene)
    p=scene.dssolc
    if p.use_masks:
        raise RuntimeError('Quick Draft cannot use external full-resolution mask sequences. Disable masks or choose Existing PNGs.')
    folder,raw_dir,fx_dir=_new_run(scene)
    prefix=os.path.join(raw_dir,'frame_')
    p.status=f'Rendering {len(frames)} small PNGs (Blender animation renderer)...'
    with _temporary_render(scene,prefix,frames,p.max_preview_side) as scale:
        # No modal handlers and no timers controlling renders. This call is the
        # normal Blender animation renderer, compatible with renderer plug-ins
        # that support Render > Render Animation (including Octane).
        result = bpy.ops.render.render(animation=True,scene=scene.name)
    if 'CANCELLED' in result:
        raise RuntimeError('Animation render was cancelled. Render settings were restored.')
    files = _png_files(raw_dir)
    if len(files)<len(frames):
        raise RuntimeError(f'Only {len(files)}/{len(frames)} PNGs saved. Check Octane output or use Existing PNGs.')
    files=files[:len(frames)]
    after=[os.path.join(fx_dir,f'fx_{i+1:04d}.png') for i in range(len(files))]
    stats=_fx_sequence(scene,files,after,files,scale=scale,preview=True)
    manifest=os.path.join(folder,'preview.json')
    _write_manifest(manifest,files,files,after,scale,draft=True)
    return manifest,stats


def _regenerate(scene):
    p=scene.dssolc
    info=_read_manifest(p.manifest_path,require_fx=False)
    stats=_fx_sequence(scene,info['before'],info['after'],info['original'],info['scale'],preview=True)
    return stats


def _refresh_play_buffers(scene):
    info=_read_manifest(scene.dssolc.manifest_path)
    after_buf,dims = _load_buffers_for_paths(info['after'])
    st=_SESSIONS.get(_scene_id(scene))
    if st is not None:
        if (len(st['before_buffer'])!=len(after_buf) or len(st['before_buffer'][0]) != len(after_buf[0])):
            raise RuntimeError('New FX buffer sizes differ: rebuild preview')
        st['after_buffer']=after_buf
        st['playing']=False
        st['show_effect']=True
        _set_player_frame(scene)
    return None


def _apply_preset(p):
    if p.preset == 'REF':
        p.intensity=.86; p.sharpness=.30; p.softness=.68; p.max_flashes=2; p.duration=4
        p.min_brightness=.48; p.selectivity=97.2; p.activation=.95; p.cooldown=5
        p.diamond_ray_length=24.; p.gold_ray_length=20.; p.diamond_core=5.; p.gold_core=4.; p.adapt_mode='AUTO'
        p.flash_shape='SOFT'; p.glow_size=1.9; p.halo_strength=.45
    elif p.preset == 'DARK':
        p.intensity=1.15; p.sharpness=.72; p.softness=.39; p.max_flashes=3; p.duration=4
        p.min_brightness=.30; p.selectivity=96.5; p.activation=.95; p.cooldown=5
        p.adapt_mode='DARK'; p.flash_shape='SOFT'; p.glow_size=2.3; p.halo_strength=.55
    elif p.preset == 'SOFT':
        p.intensity=.58; p.sharpness=.52; p.softness=.70; p.max_flashes=2; p.duration=4
        p.min_brightness=.48; p.selectivity=98.5; p.activation=.8; p.cooldown=7; p.adapt_mode='AUTO'; p.flash_shape='SOFT'; p.glow_size=2.5; p.halo_strength=.65
    elif p.preset == 'AD':
        p.intensity=1.6; p.sharpness=.95; p.softness=.16; p.max_flashes=5; p.duration=3
        p.min_brightness=.37; p.selectivity=95.8; p.activation=1.; p.cooldown=3; p.adapt_mode='AUTO'; p.flash_shape='ELLIPSE'; p.glow_size=2.0; p.halo_strength=.70


class DSSOLCSettings(PropertyGroup):
    source: EnumProperty(name='Preview Source', items=[
        ('SCENE','Quick Draft from Scene','Render low-resolution frames with current render engine'),
        ('PNGS','Existing PNG Sequence','Use existing PNG files, no new render')], default='SCENE')
    png_input_dir: StringProperty(name='PNG Input Folder', subtype='DIR_PATH')
    output_dir: StringProperty(name='Output Folder', subtype='DIR_PATH', default='//DiamondSparkle_Processed/')
    cache_dir: StringProperty(name='Mini Cache Folder', subtype='DIR_PATH', default='//DiamondSparkle_Previews/')
    manifest_path: StringProperty(name='Last Preview Manifest', subtype='FILE_PATH', default='', options={'HIDDEN'})
    start_frame: IntProperty(name='Start Frame / PNG #', default=1, min=1)
    preview_frames: IntProperty(name='Preview Frames', default=8, min=2, max=72)
    every_n: IntProperty(name='Every N-th Frame', default=1, min=1, max=60)
    max_preview_side: IntProperty(name='Preview Long Side (px)', default=640, min=160, max=1200)
    fps: IntProperty(name='Playback FPS', default=15, min=2, max=60)
    preview_visibility: FloatProperty(name='Mini FX Boost', default=1.0, min=1., max=3.)
    preview_position: IntProperty(name='Scrub Mini Frame',default=1,min=1,max=72,update=_on_scrub_position)
    status: StringProperty(name='Status',default='Choose source, then Build Preview')

    target_mode: EnumProperty(name='Apply To', items=[
        ('DIAMOND','Only Stone / Glass','Restrict to gemstone-like regions'),
        ('GOLD','Only Gold / Metal','Restrict to gold regions'),
        ('BOTH','Stone + Gold','Apply to both kinds')],default='DIAMOND')
    preset: EnumProperty(name='Look Preset', items=[
        ('REF','Premium Reference','Short restrained flashes'),
        ('DARK','Dark Luxury','Lower brightness requirements'),
        ('SOFT','Soft Elegant','Softer glow'),
        ('AD','Commercial','Brighter more obvious rays')],default='REF')
    intensity: FloatProperty(name='Intensity',default=1.25,min=0.,max=3.)
    max_flashes: IntProperty(name='Max Flashes',default=3,min=1,max=15)
    duration: IntProperty(name='Duration (frames)',default=4,min=1,max=12)
    cooldown: IntProperty(name='Cooldown (frames)',default=5,min=1,max=50)
    activation: FloatProperty(name='Activation',default=.98,min=0.,max=1.)
    selectivity: FloatProperty(name='Highlight Selectivity',default=97.2,min=80.,max=99.99)
    min_brightness: FloatProperty(name='Minimum Brightness',default=.42,min=0.,max=1.)
    rise_sensitivity: FloatProperty(name='Highlight Change',default=.065,min=.0,max=1.)
    spacing: IntProperty(name='Min Flash Spacing',default=45,min=5,max=250)
    flash_shape: EnumProperty(name='Flash Type',items=[
        ('SOFT','Soft Light Flash (No Stars)','Diffuse luminous pulse with NO star-shaped rays'),
        ('ELLIPSE','Soft Elliptical Flash','Slightly elongated luminous pulse without straight rays'),
        ('STAR','Star Rays (Legacy)','Classic ray-shaped star sparkle')],default='SOFT')
    glow_size: FloatProperty(name='Glow Size',default=2.15,min=.25,max=8.,description='Size of soft bloom flash relative to core size')
    halo_strength: FloatProperty(name='Glow / Halo Strength',default=.55,min=0.,max=2.,description='Brightness of diffused outer glow')
    ellipse_ratio: FloatProperty(name='Elliptical Stretch',default=1.7,min=1.,max=4.,description='Stretch of the elliptical light glow (without straight rays)')
    ray_count: IntProperty(name='Ray Direction Pairs',default=3,min=2,max=4)
    sharpness: FloatProperty(name='Sharpness',default=.30,min=0.,max=1.)
    softness: FloatProperty(name='Diffusion',default=.68,min=0.,max=1.)
    diamond_ray_length: FloatProperty(name='Stone Ray Length',default=24.,min=1.,max=200.)
    diamond_core: FloatProperty(name='Stone Core',default=5.,min=.5,max=30.)
    gold_ray_length: FloatProperty(name='Gold Ray Length',default=20.,min=1.,max=200.)
    gold_core: FloatProperty(name='Gold Core',default=4.,min=.5,max=30.)
    diamond_color: FloatVectorProperty(name='Stone Color',subtype='COLOR',size=3,min=0.,max=1.,default=(1.,1.,1.))
    gold_color: FloatVectorProperty(name='Gold Color',subtype='COLOR',size=3,min=0.,max=1.,default=(1.,.91,.69))
    palette_source_mix: FloatProperty(name='Palette + Original Light Mix',default=.18,min=0.,max=1.,description='0 = selected palette color; 1 = underlying PNG highlight color')
    pal_white: FloatVectorProperty(name='White',subtype='COLOR',size=3,min=0.,max=1.,default=(1.,1.,1.))
    pal_yellow: FloatVectorProperty(name='Yellow',subtype='COLOR',size=3,min=0.,max=1.,default=(1.,.88,.42))
    pal_blue: FloatVectorProperty(name='Blue',subtype='COLOR',size=3,min=0.,max=1.,default=(.47,.72,1.))
    pal_purple: FloatVectorProperty(name='Purple',subtype='COLOR',size=3,min=0.,max=1.,default=(.78,.55,1.))
    pal_orange: FloatVectorProperty(name='Orange',subtype='COLOR',size=3,min=0.,max=1.,default=(1.,.57,.25))
    pal_lime: FloatVectorProperty(name='Lime Green',subtype='COLOR',size=3,min=0.,max=1.,default=(.69,1.,.37))
    enable_white: BoolProperty(name='White',default=True)
    enable_yellow: BoolProperty(name='Yellow',default=True)
    enable_blue: BoolProperty(name='Blue',default=True)
    enable_purple: BoolProperty(name='Purple',default=True)
    enable_orange: BoolProperty(name='Orange',default=True)
    enable_lime: BoolProperty(name='Lime Green',default=True)
    color_mode: EnumProperty(name='Color Style',items=[
        ('BLEND','Mix with Original Light','Mix custom color with highlight hue'),
        ('CUSTOM','Custom Color','Use exact color'),
        ('SOURCE','Use Original Highlight','Use RGB of render highlight'),
        ('PRISM','Prism / Multicolor','Editable six-color palette: check each desired color')],default='PRISM')
    source_mix: FloatProperty(name='Original Light Mix',default=.35,min=0.,max=1.)
    adapt_mode: EnumProperty(name='Light Mood', items=[
        ('AUTO','Auto','Read brightness from current PNG'),
        ('DARK','Dark Scene','Low-key scene'),
        ('BRIGHT','Bright Scene','High-key scene'),
        ('OFF','Manual','No automatic adaptation')],default='AUTO')
    adapt_strength: FloatProperty(name='Adaptation Strength',default=.65,min=0.,max=1.)
    seed: IntProperty(name='Variation Seed',default=11,min=0,max=999999)
    use_masks: BoolProperty(name='Use Exact PNG Masks',default=False)
    stone_mask_dir: StringProperty(name='Stone Mask Folder',subtype='DIR_PATH')
    gold_mask_dir: StringProperty(name='Gold Mask Folder',subtype='DIR_PATH')
    mask_channel: EnumProperty(name='Mask Channel',items=[
        ('RGB_ALPHA','White × Alpha','White values combined with alpha'),
        ('RGB','White RGB','White = affected'),
        ('ALPHA','Alpha','Alpha = affected')],default='RGB')
    show_centers: BoolProperty(name='Show Pink Detection Rings (Preview Only)',default=False,description='Shows exactly where sparkles are placed; only in mini preview, not final output')


class DSSOLC_OT_show_small_editor(Operator):
    bl_idname = 'dssolc.show_small_editor'
    bl_label = 'SHOW PREVIEW IN SMALL PANEL'
    bl_description = 'Use an existing Image Editor or replace the smallest non-3D panel (usually left Shader Editor). Never replaces Octane Render Viewport.'

    def execute(self, context):
        scene = context.scene
        try:
            st = _SESSIONS.get(_scene_id(scene))
            if st is None:
                _open_player(context, scene, _resolve_manifest(scene))
            if _attach_editor(context, scene):
                return {'FINISHED'}
            screen = context.window.screen
            candidates = [a for a in screen.areas if a.type in
                          {'NODE_EDITOR', 'TEXT_EDITOR', 'CONSOLE', 'SEQUENCE_EDITOR', 'DOPESHEET_EDITOR'}]
            if not candidates:
                raise RuntimeError('No small panel available. Split an area and switch it to Image Editor.')
            area = min(candidates, key=lambda a: a.width*a.height)
            _AREA_RESTORE[area.as_pointer()] = (area, area.type, area.ui_type)
            area.type = 'IMAGE_EDITOR'
            if not _attach_editor(context, scene):
                raise RuntimeError('Could not show preview in selected Image Editor')
            scene.dssolc.status = 'Mini preview shown in small editor; original panel can be restored.'
            return {'FINISHED'}
        except Exception as e:
            scene.dssolc.status = str(e)
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}


class DSSOLC_OT_restore_small_editor(Operator):
    bl_idname = 'dssolc.restore_small_editor'
    bl_label = 'RESTORE SMALL PANEL'
    bl_description = 'Restore the editor that was replaced for the mini preview'

    def execute(self, context):
        restored = 0
        for key, saved in list(_AREA_RESTORE.items()):
            area, original, ui_type = saved
            try:
                if area.type == 'IMAGE_EDITOR':
                    area.type = original
                    if ui_type:
                        area.ui_type = ui_type
                    restored += 1
            except ReferenceError:
                pass
            except Exception:
                traceback.print_exc()
            _AREA_RESTORE.pop(key, None)
        self.report({'INFO'}, f'Restored {restored} small panels')
        return {'FINISHED'}


class DSSOLC_OT_preset(Operator):
    bl_idname='dssolc.preset'
    bl_label='Apply Preset'
    def execute(self,context):
        try:
            _apply_preset(context.scene.dssolc)
            context.scene.dssolc.status='Preset applied. Press Rebuild FX; no re-render needed.'
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}


class DSSOLC_OT_build(Operator):
    bl_idname='dssolc.build'
    bl_label='1 - Build Mini Preview'
    bl_description='Create small PNG preview (render current scene or use existing PNGs); no modal render timers'
    def execute(self,context):
        p=context.scene.dssolc
        try:
            _check_core()
            if p.source=='PNGS':
                if not p.png_input_dir:
                    p.png_input_dir = os.path.dirname(context.scene.render.frame_path(frame=context.scene.frame_start))
                p.status='Reading existing PNGs...'
                manifest, stats=_make_from_existing(context.scene)
            else:
                manifest, stats=_make_from_scene(context.scene)
            n = _open_player(context,context.scene,manifest)
            p.status=f'Ready: {n} frames; {stats["events"]} flash events; FX frames {stats["visible_frames"]}. Press Play.'
            self.report({'INFO'},p.status)
            return {'FINISHED'}
        except Exception as exc:
            _err('Build Preview failed: '+str(exc),exc)
            p.status='Build failed: '+str(exc)[:180]
            self.report({'ERROR'},p.status)
            return {'CANCELLED'}


class DSSOLC_OT_open(Operator):
    bl_idname='dssolc.open'
    bl_label='Open Last Preview'
    def execute(self,context):
        p=context.scene.dssolc
        try:
            if _scene_id(context.scene) not in _SESSIONS:
                _open_player(context,context.scene,_resolve_manifest(context.scene))
            if not _attach_editor(context,context.scene):
                self.report({'WARNING'},'Open one Image Editor, then click Open Last Preview')
            else:
                self.report({'INFO'},'Mini preview opened')
            return {'FINISHED'}
        except Exception as exc:
            p.status='Open failed: '+str(exc)
            self.report({'ERROR'},p.status)
            return {'CANCELLED'}


class DSSOLC_OT_play(Operator):
    bl_idname='dssolc.play'
    bl_label='Play / Pause'
    def execute(self,context):
        p=context.scene.dssolc
        try:
            if _scene_id(context.scene) not in _SESSIONS:
                _open_player(context,context.scene,_resolve_manifest(context.scene))
            st=_SESSIONS[_scene_id(context.scene)]
            if not _attach_editor(context,context.scene):
                raise RuntimeError('Open an Image Editor, then click Open Last Preview')
            st['playing'] = not st['playing']
            st['last_tick'] = time.monotonic()
            if st['playing'] and not bpy.app.timers.is_registered(_play_timer):
                bpy.app.timers.register(_play_timer,first_interval=.02)
            p.status='Playing animated sparkle preview' if st['playing'] else 'Paused'
            return {'FINISHED'}
        except Exception as exc:
            p.status='Play: '+str(exc)
            self.report({'ERROR'},p.status)
            return {'CANCELLED'}


class DSSOLC_OT_step(Operator):
    bl_idname='dssolc.step'
    bl_label='Next Frame'
    direction: IntProperty(default=1)
    def execute(self,context):
        try:
            st=_SESSIONS.get(_scene_id(context.scene))
            if st is None:
                _open_player(context,context.scene,_resolve_manifest(context.scene))
                st=_SESSIONS[_scene_id(context.scene)]
            st['playing']=False
            st['index']=(st['index']+getattr(self,'direction',1))%len(st['after_buffer'])
            _attach_editor(context,context.scene)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}


class DSSOLC_OT_toggle(Operator):
    bl_idname='dssolc.toggle'
    bl_label='Before / After'
    def execute(self,context):
        try:
            st=_SESSIONS.get(_scene_id(context.scene))
            if st is None:
                _open_player(context,context.scene,_resolve_manifest(context.scene))
                st=_SESSIONS[_scene_id(context.scene)]
            st['show_effect']=not st['show_effect']
            _attach_editor(context,context.scene)
            context.scene.dssolc.status='With sparkles' if st['show_effect'] else 'Original PNG'
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}


class DSSOLC_OT_rebuild(Operator):
    bl_idname='dssolc.rebuild'
    bl_label='Rebuild FX (No Render)'
    bl_description='Apply current sparkle controls to existing mini PNGs, no re-render'
    def execute(self,context):
        p=context.scene.dssolc
        try:
            p.manifest_path=_resolve_manifest(context.scene)
            stats=_regenerate(context.scene)
            if _scene_id(context.scene) in _SESSIONS:
                _refresh_play_buffers(context.scene)
                _attach_editor(context,context.scene)
            else:
                _open_player(context,context.scene,_resolve_manifest(context.scene))
            p.status=f'FX updated: {stats["events"]} flash events; {stats["visible_frames"]} visible frames.'
            self.report({'INFO'},p.status)
            return {'FINISHED'}
        except Exception as exc:
            p.status='Rebuild failed: '+str(exc)
            self.report({'ERROR'},p.status)
            return {'CANCELLED'}


class DSSOLC_OT_export(Operator):
    bl_idname='dssolc.export'
    bl_label='Process Full PNG Sequence'
    bl_description='Non-destructively process original full-size PNGs to a separate output folder'
    def execute(self,context):
        p=context.scene.dssolc
        try:
            _check_core()
            source = _png_files(p.png_input_dir)
            if not source:
                raise RuntimeError('Choose an existing PNG Input Folder')
            dst = bpy.path.abspath(p.output_dir)
            if not dst:
                raise RuntimeError('Choose an Output Folder')
            os.makedirs(dst,exist_ok=True)
            dst=os.path.realpath(dst)
            for f in source:
                if os.path.realpath(os.path.dirname(f))==dst:
                    raise RuntimeError('Output cannot overwrite input PNGs! Choose another folder.')
            out=[os.path.join(dst,os.path.basename(f)) for f in source]
            stats=_fx_sequence(context.scene,source,out,source,scale=1.0,preview=False)
            p.status=f'Processed {len(source)} full-size PNGs to {dst}. {stats["events"]} flash events.'
            self.report({'INFO'},p.status)
            return {'FINISHED'}
        except Exception as exc:
            p.status='Export failed: '+str(exc)
            self.report({'ERROR'},p.status)
            return {'CANCELLED'}


class DSSOLC_PT_view(Panel):
    bl_label='Octane Live — Color Preview v1.3'
    bl_idname='DSSOLC_PT_view'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='Octane Sparkle 1.3'
    def draw(self,context):
        _draw_ui(self.layout,context)


class DSSOLC_PT_image(Panel):
    bl_label='Octane Live — Color Preview v1.3'
    bl_idname='DSSOLC_PT_image'
    bl_space_type='IMAGE_EDITOR'
    bl_region_type='UI'
    bl_category='Octane Sparkle 1.3'
    def draw(self,context):
        _draw_ui(self.layout,context)


def _draw_ui(layout, context):
    p = context.scene.dssolc
    scene = context.scene
    if CORE_ERROR:
        box = layout.box(); box.alert = True
        box.label(text='Cannot load color engine: ' + CORE_ERROR[:70], icon='ERROR')
        return

    box = layout.box()
    box.label(text='1. SMALL ANIMATED PREVIEW', icon='RENDER_ANIMATION')
    box.prop(p, 'source', text='Source')
    if p.source == 'PNGS':
        box.prop(p, 'png_input_dir', text='Existing PNGs')
        box.prop(p, 'start_frame', text='PNG Number')
    else:
        box.prop(p, 'start_frame', text='Start Frame')
    row=box.row(align=True)
    row.prop(p,'preview_frames',text='Frames')
    row.prop(p,'every_n',text='Step')
    box.prop(p,'max_preview_side',text='Preview Size')
    box.operator('dssolc.build',text='BUILD COLOR MINI PREVIEW',icon='RENDER_ANIMATION')
    box.operator('dssolc.open',text='OPEN MINI PREVIEW',icon='IMAGE_DATA')
    box.operator('dssolc.show_small_editor',text='SHOW PREVIEW IN SMALL PANEL',icon='IMAGE_DATA')
    if _AREA_RESTORE:
        box.operator('dssolc.restore_small_editor',text='RESTORE SMALL PANEL',icon='LOOP_BACK')
    row=box.row(align=True)
    row.operator('dssolc.play',text='Play / Pause',icon='PLAY')
    row.operator('dssolc.toggle',text='Before / After',icon='IMAGE_DATA')
    row=box.row(align=True)
    row.operator('dssolc.step',text='Prev',icon='BACK').direction=-1
    row.operator('dssolc.step',text='Next',icon='FORWARD').direction=1
    box.prop(p,'fps',text='FPS')
    box.prop(p,'preview_position',text='Mini Frame')
    box.prop(p,'preview_visibility',text='Preview Visibility')
    box.operator('dssolc.rebuild',text='UPDATE COLORS - NO RERENDER',icon='FILE_REFRESH')
    box.label(text='Preview appears in an Image Editor area.')

    color=layout.box()
    color.label(text='2. COLORED SOFT FLASHES',icon='COLOR')
    color.prop(p,'target_mode',text='Apply To')
    color.prop(p,'intensity',text='Flash Intensity',slider=True)
    color.prop(p,'max_flashes',text='Max Flashes')
    color.prop(p,'duration',text='Flash Duration')
    color.prop(p,'flash_shape',text='Flash Shape')
    color.prop(p,'diamond_core',text='Stone Core Size')
    color.prop(p,'glow_size',text='Glow Size')
    color.prop(p,'halo_strength',text='Halo Strength')
    color.prop(p,'min_brightness',text='Brightness Threshold')
    color.prop(p,'selectivity',text='Highlight Selectivity')
    color.prop(p,'activation',text='Activation')
    color.prop(p,'color_mode',text='Color Style')
    if p.color_mode == 'PRISM':
        color.label(text='Select any combination:')
        for key in ('white','yellow','blue','purple','orange','lime'):
            row = color.row(align=True)
            row.prop(p,'enable_'+key,text='')
            row.prop(p,'pal_'+key,text=key.title())
        color.prop(p,'palette_source_mix',text='Original Light Mix')
    elif p.color_mode in ('BLEND','CUSTOM'):
        color.prop(p,'diamond_color',text='Stone Color')
        if p.target_mode != 'DIAMOND':
            color.prop(p,'gold_color',text='Gold Color')
        if p.color_mode == 'BLEND':
            color.prop(p,'source_mix')
    if p.flash_shape=='ELLIPSE':
        color.prop(p,'ellipse_ratio')
    if p.flash_shape=='STAR':
        color.prop(p,'diamond_ray_length')
        color.prop(p,'gold_ray_length')
    color.label(text='Colors: MINI and FINAL PNGs.')
    color.label(text='Live Octane Viewport = native Bloom only.')

    full=layout.box()
    full.label(text='3. FRAME-BAKE v1.3',icon='OUTPUT')
    full.label(text='One Blender Output folder. PNG at 100%.')
    full.operator('dssolc.render_final_colors_v13',text='V1.3: RENDER + BAKE EVERY FRAME',icon='RENDER_ANIMATION')
    full.operator('dssolc.process_existing_colors',text='RECOVER EXISTING PNGs (OPTIONAL)',icon='IMAGE_DATA')
    full.operator('dssolc.check_bake_v13',text='CHECK V1.3 BAKE STATUS',icon='INFO')
    status=getattr(scene.dssol, 'color_status', 'Ready')
    for i in range(0, min(220,len(status)), 70):
        full.label(text=status[i:i+70])
    full.label(text='Check status: BAKE X/Y; flash events.')
    full.label(text='Cancel-safe: finished PNGs stay finished.')
    if p.status:
        layout.label(text=p.status[:75],icon='INFO')


CLASSES=(DSSOLCSettings,DSSOLC_OT_show_small_editor,DSSOLC_OT_restore_small_editor,DSSOLC_OT_preset,DSSOLC_OT_build,DSSOLC_OT_open,DSSOLC_OT_play,
         DSSOLC_OT_step,DSSOLC_OT_toggle,DSSOLC_OT_rebuild,DSSOLC_OT_export,DSSOLC_PT_view,DSSOLC_PT_image)


def register():
    global _UNREGISTERING
    _UNREGISTERING=False
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.dssolc=PointerProperty(type=DSSOLCSettings)


def unregister():
    global _UNREGISTERING
    _UNREGISTERING=True
    for st in _SESSIONS.values():
        st['playing']=False
    if bpy.app.timers.is_registered(_play_timer):
        bpy.app.timers.unregister(_play_timer)
    for st in _SESSIONS.values():
        im=st.get('player')
        if im is not None and im.name in bpy.data.images:
            bpy.data.images.remove(im)
    _SESSIONS.clear()
    if hasattr(bpy.types.Scene,'dssolc'):
        del bpy.types.Scene.dssolc
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
