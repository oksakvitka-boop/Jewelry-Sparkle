"""Blender integration: process Octane's PNGs ONE FRAME AT A TIME.

Render writes to the user's existing Blender Output folder. A pure-Python
worker watches the complete PNG files and atomically inserts the same colored
sparkle effect used in the mini preview after EACH rendered frame. It does not
wait for the render_complete callback, and can survive missed Octane handler
notifications. Previously processed frames stay ready on render cancellation.
"""
import os
import threading
import time
import traceback

import bpy
from bpy.app.handlers import persistent
from bpy.types import Operator

from . import color_preview, frame_worker

_ACTIVE_JOB = None
_TIMER_ACTIVE = False


def _status(scene, value):
    try:
        scene.dssol.color_status = str(value)[:250]
    except Exception:
        pass
    print('[Octane Live Color] ' + str(value))


def _frame_path(scene, frame):
    return os.path.realpath(bpy.path.abspath(scene.render.frame_path(frame=int(frame))))


def _get_config(scene, width):
    cfg = color_preview._engine_cfg(scene.dssolc, scale=1., preview=False)
    if cfg['color_mode'] == 'PRISM' and not cfg['palette_colors']:
        raise RuntimeError('Enable at least one palette color')
    # The preview's authored sizes are calibrated to a 1080 px-wide final PNG.
    scale = width / 1080.0
    for key in ('diamond_core', 'gold_core', 'diamond_ray_length',
                'gold_ray_length', 'min_distance'):
        cfg[key] = max(.8, cfg[key] * scale)
    return cfg


def _snapshot(scene, paths, use_existing=False):
    # Derive physical X width from scene settings at 100%; unlike the previous
    # version, this does NOT require the first finished PNG to exist yet.
    x = int(scene.render.resolution_x * scene.render.resolution_percentage / 100)
    if x <= 0:
        raise RuntimeError('Invalid render width')
    config = _get_config(scene, x)
    job = frame_worker.new_job(paths, config, scene.name)
    if use_existing:
        job['allow_existing'] = True
        job['initial'] = {p: None for p in paths}
        with job['lock']:
            job['finished_at'] = time.monotonic()
    return job


def _background_start(job):
    global _ACTIVE_JOB, _TIMER_ACTIVE
    if _ACTIVE_JOB is not None and not _ACTIVE_JOB.get('done'):
        raise RuntimeError('A sparkle job is already running')
    _ACTIVE_JOB = job
    thread = threading.Thread(
        target=frame_worker.process_stream, args=(job,), daemon=True,
        name='OctaneSparkleFrameByFrame')
    job['thread'] = thread
    thread.start()
    if not _TIMER_ACTIVE:
        bpy.app.timers.register(_poll_worker, first_interval=.7)
        _TIMER_ACTIVE = True


def _poll_worker():
    global _TIMER_ACTIVE, _ACTIVE_JOB
    job = _ACTIVE_JOB
    if job is None:
        _TIMER_ACTIVE = False
        return None
    scene = bpy.data.scenes.get(job['scene_name'])
    with job['lock']:
        status = job['status']
        done = job['done']
        failures = list(job['failed'])
    if scene is not None:
        # Status updated on the UI thread only.
        try:
            scene.dssol.color_status = status[:250]
        except Exception:
            pass
    if done:
        print('[Octane Live Color] ' + status)
        if failures:
            print('[Octane Live Color] Errors:', failures[:10])
        _ACTIVE_JOB = None
        _TIMER_ACTIVE = False
        return None
    return .7


@persistent
def _render_write(scene):
    # Reliable Blender frame-write hint. Worker also polls complete files,
    # because some Octane builds do not issue render_write for every frame.
    job = _ACTIVE_JOB
    if job and scene.name == job['scene_name']:
        job['last_render_write_frame'] = int(scene.frame_current)
        job['written_event'].set()


@persistent
def _render_complete(scene):
    job = _ACTIVE_JOB
    if not job or scene.name != job['scene_name']:
        return
    with job['lock']:
        job['finished_at'] = time.monotonic()
    _status(scene, 'v1.3 Octane finished. Finishing per-frame BAKE; check counter below.')


@persistent
def _render_cancel(scene):
    job = _ACTIVE_JOB
    if not job or scene.name != job['scene_name']:
        return
    with job['lock']:
        job['cancelled'] = True
        job['finished_at'] = time.monotonic()
    _status(scene, 'v1.3 Render stopped. Keeping previously baked PNGs.')


class DSSOLC_OT_render_final_colors(Operator):
    bl_idname = 'dssolc.render_final_colors_v13'
    bl_label = 'V1.3: RENDER + BAKE EVERY FRAME'
    bl_description = ('Render with Octane. Every fully written PNG receives colored '
                      'flashes automatically, before the rest of the animation ends.')

    def execute(self, context):
        scene = context.scene
        if _ACTIVE_JOB is not None and not _ACTIVE_JOB.get('done'):
            self.report({'ERROR'}, 'A sparkle worker is already running')
            return {'CANCELLED'}
        if scene.render.engine != 'octane':
            self.report({'ERROR'}, 'Choose Octane render engine')
            return {'CANCELLED'}
        if scene.render.image_settings.file_format != 'PNG':
            self.report({'ERROR'}, 'Use PNG (8/16 bit). EXR is not supported by the color sparkle engine.')
            return {'CANCELLED'}
        scene.render.resolution_percentage = 100
        scene.frame_step = 1
        frames = list(range(scene.frame_start, scene.frame_end + 1))
        if not frames:
            self.report({'ERROR'}, 'Empty animation range')
            return {'CANCELLED'}
        try:
            paths = [_frame_path(scene, i) for i in frames]
            if len(set(paths)) != len(paths):
                raise RuntimeError('Output paths overlap across frames')
            if any(os.path.splitext(path)[1].lower() != '.png' for path in paths):
                raise RuntimeError('Enable PNG extension in Blender Output settings')
            folders = set(os.path.dirname(path) for path in paths)
            for folder in folders:
                os.makedirs(folder, exist_ok=True)
            job = _snapshot(scene, paths)
            _background_start(job)
            _status(scene, f'v1.3 WORKER ACTIVE: 0/{len(frames)}. Waiting for {os.path.basename(paths[0])} in Blender Output.')
            result = bpy.ops.render.render('INVOKE_DEFAULT', animation=True, scene=scene.name)
            if 'CANCELLED' in result:
                raise RuntimeError('Octane render did not start')
        except Exception as exc:
            if _ACTIVE_JOB is not None and _ACTIVE_JOB.get('scene_name') == scene.name:
                with _ACTIVE_JOB['lock']:
                    _ACTIVE_JOB['cancelled'] = True
                    _ACTIVE_JOB['finished_at'] = time.monotonic()
            _status(scene, 'Render start failed: ' + str(exc))
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class DSSOLC_OT_existing_colors(Operator):
    bl_idname = 'dssolc.process_existing_colors'
    bl_label = 'COLORIZE EXISTING PNGs'
    bl_description = ('Optional recovery only. Do not use twice on already sparkle-treated '
                      'PNGs; this replaces files in place.')

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        scene = context.scene
        if _ACTIVE_JOB is not None and not _ACTIVE_JOB.get('done'):
            self.report({'ERROR'}, 'Another sparkle processing task is running')
            return {'CANCELLED'}
        if scene.render.image_settings.file_format != 'PNG':
            self.report({'ERROR'}, 'Choose PNG in Blender Output')
            return {'CANCELLED'}
        try:
            frames = range(scene.frame_start, scene.frame_end + 1, max(1, scene.frame_step))
            paths = [_frame_path(scene, f) for f in frames]
            paths = [p for p in paths if os.path.isfile(p) and frame_worker.complete_png(p)]
            if not paths:
                raise RuntimeError('No complete PNG frames found in Blender Output')
            job = _snapshot(scene, paths, use_existing=True)
            _background_start(job)
            _status(scene, f'Recovering {len(paths)} saved PNGs in background. Do not close Blender yet.')
            self.report({'INFO'}, f'Colorizing {len(paths)} existing PNGs in place.')
        except Exception as exc:
            _status(scene, str(exc))
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class DSSOLC_OT_check_v13(Operator):
    bl_idname = 'dssolc.check_bake_v13'
    bl_label = 'CHECK V1.3 BAKE STATUS'
    bl_description = 'Show how many output PNG frames were really processed with sparkles'

    def execute(self, context):
        job = _ACTIVE_JOB
        if job is None:
            message = context.scene.dssol.color_status
            if not message.startswith('v1.3'):
                message = ('v1.3 worker has not started in this Blender session. '
                           'Use V1.3: RENDER + BAKE EVERY FRAME.')
        else:
            with job['lock']:
                message = job['status']
        context.scene.dssol.color_status = message[:250]
        self.report({'INFO'}, message[:250])
        return {'FINISHED'}


CLASSES = (DSSOLC_OT_render_final_colors, DSSOLC_OT_existing_colors, DSSOLC_OT_check_v13)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    for handlers, callback in (
        (bpy.app.handlers.render_write, _render_write),
        (bpy.app.handlers.render_complete, _render_complete),
        (bpy.app.handlers.render_cancel, _render_cancel),
    ):
        if callback not in handlers:
            handlers.append(callback)


def unregister():
    global _ACTIVE_JOB
    if _ACTIVE_JOB is not None and not _ACTIVE_JOB.get('done'):
        # Do not stop committed frame processing or touch bpy from its thread;
        # must fully exit Blender before uninstalling during an ongoing render.
        _ACTIVE_JOB['stop'].set()
    for handlers, callback in (
        (bpy.app.handlers.render_write, _render_write),
        (bpy.app.handlers.render_complete, _render_complete),
        (bpy.app.handlers.render_cancel, _render_cancel),
    ):
        if callback in handlers:
            handlers.remove(callback)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
