bl_info = {
    "name": "Diamond Sparkle - Octane Live v1.3 (Frame Bake Fix)",
    "author": "OpenAI",
    "version": (1, 3, 0),
    "blender": (5, 2, 0),
    "location": "3D Viewport > N > Octane Sparkle 1.3",
    "description": "v1.3 fix: unique install, exact frame progress, PNG detection, live per-frame processing.",
    "category": "Render",
}

import bpy
import json
import traceback
from bpy.types import Operator, Panel, PropertyGroup
from bpy.props import BoolProperty, FloatProperty, IntProperty, EnumProperty, StringProperty, PointerProperty

# This add-on intentionally does NOT import or modify Jewelry HDRI Studio,
# Diamond Sparkle Studio's PNG add-ons, lights, materials, World, output settings,
# image sequences, or animation curves.

_PROPERTY_NAMES = (
    "on_off", "cutoff", "bloom_power", "glare_power", "glare_ray_amount",
    "glare_blur", "glare_angle", "scale_with_film", "spread_start",
    "spread_end", "spectral_intencity", "spectral_shift",
)
_GUARD = False


def _octane_target_objects(scene, target_mode):
    """Use actual Octane Blender RNA paths, not guessed node identifiers."""
    result = []
    if target_mode in {'BOTH', 'VIEW'}:
        view = getattr(scene, "oct_view_cam", None)
        post = getattr(view, "post_processing", None)
        if post is not None:
            result.append(("VIEW", view, post))
    if target_mode in {'BOTH', 'CAMERA'}:
        camera = getattr(scene, "camera", None)
        camdata = getattr(camera, "data", None)
        octcam = getattr(camdata, "octane", None)
        post = getattr(octcam, "post_processing", None)
        if post is not None:
            result.append(("CAMERA", octcam, post))
    return result


def _snapshot(scene, targets):
    settings = scene.dssol
    if settings.backup_json:
        return
    save = {}
    for label, owner, post in targets:
        save[label] = {
            "owner_postprocess": getattr(owner, "postprocess", None),
            "properties": {p: getattr(post, p) for p in _PROPERTY_NAMES if hasattr(post, p)},
        }
        if label == 'CAMERA':
            save[label]["camera_name"] = scene.camera.data.name
    settings.backup_json = json.dumps(save)


def _set_value_if_available(obj, name, value):
    if hasattr(obj, name):
        setattr(obj, name, value)
        return True
    return False


def _get_actual_postprocess(scene, target_mode='BOTH'):
    return _octane_target_objects(scene, target_mode)


def _native_values(settings):
    # Disabling rays uses Octane's minimum permitted glare power, not zero.
    # This produces Bloom (diffuse light) without drawing long star spokes.
    glare = settings.glare_power if settings.enable_rays else 0.001
    return {
        "cutoff": settings.highlight_cutoff,
        "bloom_power": settings.bloom_power,
        "glare_power": glare,
        "glare_ray_amount": settings.glare_ray_count,
        "glare_blur": settings.glare_blur,
        "glare_angle": 0.0,
        "scale_with_film": True,
        "spread_start": settings.spread_start,
        "spread_end": settings.spread_end,
        "spectral_intencity": settings.spectral_intensity if settings.enable_rays else 0.0,
    }


def _refresh_octane_view(scene):
    # OTOY camera UI source forces a depsgraph update by setting filter_size
    # to itself, because some add-on properties do not tag it automatically.
    try:
        scene.render.filter_size = scene.render.filter_size
    except Exception:
        pass
    try:
        scene.update_tag()
    except Exception:
        pass
    for scr in bpy.data.screens:
        for area in scr.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _apply_native(scene, take_backup=True):
    settings = scene.dssol
    if getattr(scene.render, 'engine', '') != 'octane':
        settings.status = "Choose OctaneRender as render engine first"
        return False
    targets = _get_actual_postprocess(scene, settings.target_mode)
    expected = 2 if settings.target_mode == 'BOTH' else 1
    if len(targets) != expected:
        settings.status = "Octane Postprocess RNA not found: check Octane add-on and camera"
        return False
    # Backup only when successfully connected to all intended targets.
    if take_backup:
        _snapshot(scene, targets)
    values = _native_values(settings)
    for label, owner, post in targets:
        _set_value_if_available(owner, 'postprocess', True)
        _set_value_if_available(post, 'on_off', True)
        for key, val in values.items():
            _set_value_if_available(post, key, val)
    settings.status = "LIVE: Octane " + settings.target_mode + " - native Bloom active"
    _refresh_octane_view(scene)
    return True


def _live_update(self, context):
    global _GUARD
    if _GUARD:
        return
    scene = getattr(context, "scene", None)
    if scene is None or not getattr(self, 'live_enabled', False):
        return
    try:
        _apply_native(scene, take_backup=True)
    except Exception as exc:
        self.status = "Octane update error: " + str(exc)[:120]
        traceback.print_exc()


class DSSOL_Settings(PropertyGroup):
    live_enabled: BoolProperty(name="Live Enabled", default=False)
    target_mode: EnumProperty(
        name="Apply To",
        description="Sets native viewport and/or final camera postprocess properties",
        items=[
            ('BOTH', 'Viewport + Final Camera', 'Same effect in Octane viewport and camera render'),
            ('VIEW', 'Viewport Only', 'Only the Octane viewport preview'),
            ('CAMERA', 'Final Camera Only', 'Only the current scene camera'),
        ],
        default='BOTH', update=_live_update,
    )
    highlight_cutoff: FloatProperty(
        name="Highlight Cutoff", description="Only highlights brighter than this produce bloom; high cuts down incidental reflections",
        min=0.0, max=50.0, soft_min=0.2, soft_max=6.0, default=1.5, precision=2, update=_live_update,
    )
    bloom_power: FloatProperty(
        name="Soft Flash Strength", description="Native Octane bloom power (not post-PNG brightness)",
        min=0.001, max=100.0, soft_min=0.1, soft_max=20.0, default=3.0, precision=2, update=_live_update,
    )
    spread_start: FloatProperty(
        name="Bloom Detail %", description="Minimum blur radius in percent of film size", min=0.0005, max=1.0,
        soft_min=0.005, soft_max=0.1, default=0.03, precision=4, update=_live_update,
    )
    spread_end: FloatProperty(
        name="Soft Flash Size %", description="Maximum bloom radius as percent of long film side", min=0.1, max=30.0,
        soft_min=0.1, soft_max=8.0, default=1.5, precision=2, update=_live_update,
    )
    enable_rays: BoolProperty(name="Add Star Rays", description="Off: smooth bloom only, no star spokes",
                                  default=False, update=_live_update)
    glare_power: FloatProperty(name="Ray Strength", min=0.001, max=100.0, soft_min=0.1, soft_max=20.0,
                               default=1.0, update=_live_update)
    glare_ray_count: IntProperty(name="Ray Count", min=1, max=8, default=3, update=_live_update)
    glare_blur: FloatProperty(name="Ray Softness", min=0.001, max=0.2, default=0.10, update=_live_update)
    spectral_intensity: FloatProperty(name="Spectral Tint", description="Octane prism-like ray tint, not a custom color picker",
                                     min=0.0, max=1.0, default=0.0, update=_live_update)
    backup_json: StringProperty(name="Prior Octane Postprocess Backup", default="", options={'HIDDEN'})
    status: StringProperty(name="Status", default="Not enabled")
    color_status: StringProperty(name="Color FX Status", default="Ready for mini preview or full-resolution color render")
    show_advanced: BoolProperty(name="Advanced Parameters", default=False)
    preset: EnumProperty(
        name="Look",
        items=[
            ('SOFT', 'Soft Diamond (no stars)', 'Short white blurred highlights'),
            ('CLEAN', 'Clean Studio', 'Low intensity neutral glow'),
            ('DARK', 'Dark Luxury', 'More visible glow in dark environments'),
            ('STAR', 'Small Star Accent', 'Optional directional rays for highlights'),
        ], default='SOFT',
    )


class DSSOL_OT_enable(Operator):
    bl_idname = 'dssol.enable'
    bl_label = 'ENABLE OCTANE LIVE'
    bl_description = 'Apply native Octane Postprocess to viewport and final camera; backup previous values'

    def execute(self, context):
        scene = context.scene
        try:
            if not _apply_native(scene, take_backup=True):
                self.report({'ERROR'}, scene.dssol.status)
                return {'CANCELLED'}
            scene.dssol.live_enabled = True
            self.report({'INFO'}, 'Octane Live enabled - scrub the timeline in rendered viewport')
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, 'Octane Live: ' + str(exc))
            traceback.print_exc()
            return {'CANCELLED'}


class DSSOL_OT_keep_and_stop(Operator):
    bl_idname = 'dssol.keep_and_stop'
    bl_label = 'STOP AUTO-SYNC (KEEP LOOK)'
    bl_description = 'Keep the current native Octane appearance, but stop automatic updates from this panel'

    def execute(self, context):
        context.scene.dssol.live_enabled = False
        context.scene.dssol.status = 'Auto-sync stopped, native Octane look remains active'
        return {'FINISHED'}


class DSSOL_OT_restore(Operator):
    bl_idname = 'dssol.restore'
    bl_label = 'RESTORE PREVIOUS OCTANE SETTINGS'
    bl_description = 'Restore native Postprocess settings backed up at first enable; no materials/lights affected'

    def execute(self, context):
        scene = context.scene
        s = scene.dssol
        if not s.backup_json:
            self.report({'WARNING'}, 'No previous values were backed up in this scene')
            return {'CANCELLED'}
        try:
            saved = json.loads(s.backup_json)
            restored = 0
            # Restore only targeted owners. Do not assume the camera is unchanged.
            for label, data in saved.items():
                if label == 'VIEW':
                    owners = _get_actual_postprocess(scene, 'VIEW')
                elif label == 'CAMERA':
                    name = data.get('camera_name')
                    camdata = bpy.data.cameras.get(name) if name else None
                    octcam = getattr(camdata, 'octane', None)
                    post = getattr(octcam, 'post_processing', None)
                    owners = [('CAMERA', octcam, post)] if post is not None else []
                else:
                    continue
                for _, owner, post in owners:
                    if data.get('owner_postprocess') is not None:
                        _set_value_if_available(owner, 'postprocess', data['owner_postprocess'])
                    for k, value in data.get('properties', {}).items():
                        _set_value_if_available(post, k, value)
                    restored += 1
            if not restored:
                self.report({'ERROR'}, 'No Octane postprocess target available for restoring')
                return {'CANCELLED'}
            s.live_enabled = False
            s.backup_json = ''
            s.status = 'Restored previous Octane Postprocess settings'
            _refresh_octane_view(scene)
            self.report({'INFO'}, s.status)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, 'Restore failed: ' + str(exc))
            traceback.print_exc()
            return {'CANCELLED'}


class DSSOL_OT_preset(Operator):
    bl_idname = 'dssol.apply_preset'
    bl_label = 'APPLY LIVE LOOK'

    def execute(self, context):
        global _GUARD
        s = context.scene.dssol
        profiles = {
            'SOFT': (1.5, 3.0, 1.5, False, 1.0),
            'CLEAN': (2.0, 1.0, 1.0, False, 1.0),
            'DARK': (1.2, 5.0, 1.8, False, 1.0),
            'STAR': (2.0, 2.0, 1.1, True, 1.4),
        }
        cutoff, bloom, size, rays, ray_strength = profiles[s.preset]
        _GUARD = True
        try:
            s.highlight_cutoff = cutoff
            s.bloom_power = bloom
            s.spread_start = 0.03
            s.spread_end = size
            s.enable_rays = rays
            s.glare_power = ray_strength
            s.glare_ray_count = 3
            s.glare_blur = 0.10
            s.spectral_intensity = 0.0
        finally:
            _GUARD = False
        if s.live_enabled:
            try:
                _apply_native(context.scene)
            except Exception as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
        self.report({'INFO'}, 'Look loaded; press ENABLE OCTANE LIVE if not already active')
        return {'FINISHED'}


class DSSOL_OT_check(Operator):
    bl_idname = 'dssol.check_octane'
    bl_label = 'CHECK OCTANE CONNECTION'

    def execute(self, context):
        scene = context.scene
        checks = []
        if scene.render.engine != 'octane':
            scene.dssol.status = 'Render engine is not Octane'
            self.report({'ERROR'}, scene.dssol.status)
            return {'CANCELLED'}
        for label, owner, post in _get_actual_postprocess(scene, 'BOTH'):
            props = [p for p in ('cutoff', 'bloom_power', 'glare_power', 'spread_end') if hasattr(post, p)]
            checks.append(label + ': ' + ', '.join(props))
        scene.dssol.status = ' | '.join(checks) if checks else 'Octane native properties not detected'
        if len(checks) < 2:
            self.report({'WARNING'}, scene.dssol.status)
        else:
            self.report({'INFO'}, 'Octane connected to Viewport and Camera')
        return {'FINISHED'}


class DSSOL_PT_panel(Panel):
    bl_label = 'Diamond Sparkle — Octane Live v1.3'
    bl_idname = 'DSSOL_PT_panel'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Octane Sparkle 1.3'

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        s = scene.dssol
        layout.label(text='v1.3 FRAME BAKE FIX', icon='CHECKMARK')
        layout.label(text='LIVE in normal Octane Render Viewport', icon='SHADING_RENDERED')
        layout.label(text='Native Bloom (viewport) + Colored FX (PNG)')
        if scene.render.engine != 'octane':
            box = layout.box()
            box.alert = True
            box.label(text='Select Octane as render engine', icon='ERROR')
            return
        layout.prop(s, 'target_mode')
        if not s.live_enabled:
            layout.operator('dssol.enable', icon='CHECKMARK')
        else:
            row = layout.row(align=True)
            row.operator('dssol.keep_and_stop', text='Pause Sync', icon='PAUSE')
            row.operator('dssol.restore', text='Restore', icon='LOOP_BACK')
        layout.separator()
        layout.prop(s, 'preset')
        layout.operator('dssol.apply_preset', icon='PRESET')
        box = layout.box()
        box.label(text='SOFT LIGHT FLASH (native Octane)')
        box.prop(s, 'bloom_power', slider=True)
        box.prop(s, 'highlight_cutoff', slider=True)
        box.prop(s, 'spread_end', slider=True)
        box.prop(s, 'enable_rays')
        if s.enable_rays:
            box.prop(s, 'glare_power', slider=True)
            box.prop(s, 'glare_ray_count')
            box.prop(s, 'glare_blur', slider=True)
            box.prop(s, 'spectral_intensity')
        layout.prop(s, 'show_advanced', icon='SETTINGS')
        if s.show_advanced:
            adv = layout.box()
            adv.prop(s, 'spread_start')
            adv.label(text='Global native Bloom; no stone-only mask.')
            flag = getattr(getattr(scene, 'octane', None), 'use_preview_post_process_setting', None)
            if flag is not None:
                adv.label(text='Use for all cameras: ' + ('ON' if flag else 'OFF'))
            adv.operator('dssol.check_octane')
        layout.separator()
        layout.label(text=s.status[:90], icon='INFO')
        layout.label(text='Scrub timeline in Octane Rendered mode.')
        layout.label(text='Colored flashes use mini preview below.')
        if s.backup_json:
            layout.operator('dssol.restore', icon='LOOP_BACK')


from . import color_preview, final_color

classes = (DSSOL_Settings, DSSOL_OT_enable, DSSOL_OT_keep_and_stop,
           DSSOL_OT_restore, DSSOL_OT_preset, DSSOL_OT_check, DSSOL_PT_panel)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.dssol = PointerProperty(type=DSSOL_Settings)
    color_preview.register()
    final_color.register()


def unregister():
    final_color.unregister()
    color_preview.unregister()
    del bpy.types.Scene.dssol
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == '__main__':
    register()
