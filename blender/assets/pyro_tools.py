# SPDX-License-Identifier: GPL-2.0-or-later
"""The Pyro tab in the 3D viewport's sidebar (N): bake the Pyro simulations of the selected
objects to disk once they look right, delete the bake to change them again, and switch the view
to one that shows the flames. The same Bake and Delete Bake show under the modifiers in the
Properties editor's Modifier tab, for the active object. A bake keeps the grids chosen in the
Pyro Simulation's Bake panel.

It also makes the Pyro modifiers' Preset menus load values: choosing a preset copies its values
into the modifier's own inputs, so every preset shows the same panel with that preset's
numbers, and any of them can be changed afterwards. Custom leaves them as they are.

smoke_assets.py installs this file into Blender's scripts/startup folder, so it loads with
Blender; no add-on needs enabling.
"""

from __future__ import annotations

import json
import os
import time

import bpy
from bpy.app.handlers import persistent

SIMULATION = "Pyro Simulation"
EMITTER = "Pyro Emitter"
PARTICLES = "Pyro Particles"
BAKE_FOLDER = "//pyro_bake"
PRESET_TABLE = "pyro_presets"  # On a modifier's node group: its presets, as JSON.
APPLIED = "pyro_preset_applied"  # On an object: the preset last loaded into each modifier.
BAKE_PREP_INPUT = "Baking"  # Hidden Pyro Simulation input: on while the Bake buttons bake.


def pyro_modifiers(obj):
    """The object's Pyro Emitter, Pyro Simulation and Pyro Particles modifiers."""
    return [modifier for modifier in getattr(obj, "modifiers", ())
            if modifier.type == "NODES" and modifier.node_group is not None
            and modifier.node_group.name.split(".")[0] in (SIMULATION, EMITTER, PARTICLES)]


def simulating(modifier):
    """A Pyro Simulation or Pyro Particles modifier: one with a simulation to bake."""
    return modifier.node_group.name.split(".")[0] in (SIMULATION, PARTICLES)


def simulations(objects):
    return [obj for obj in objects if any(simulating(m) for m in pyro_modifiers(obj))]


def bake_folder(obj, modifier):
    return f"{BAKE_FOLDER}/{bpy.path.clean_name(obj.name)}_{bpy.path.clean_name(modifier.name)}"


def simulation_modifiers(obj):
    return [modifier for modifier in pyro_modifiers(obj)
            if modifier.node_group.name.split(".")[0] == SIMULATION]


def particle_modifiers(obj):
    return [modifier for modifier in pyro_modifiers(obj)
            if modifier.node_group.name.split(".")[0] == PARTICLES]


def zone_bakes(modifier):
    """A modifier's bake entries for its Simulation Zones (Pyro Particles bakes those)."""
    return [bake for bake in modifier.bakes
            if bake.node is not None and bake.node.bl_idname == "GeometryNodeSimulationOutput"]


def pyro_bake(modifier):
    """The modifier's entry for its Bake node (what the Pyro Bake buttons bake), or None for a
    Pyro Simulation made before it had one."""
    for bake in modifier.bakes:
        node = bake.node
        if node is not None and node.bl_idname == "GeometryNodeBake":
            return bake
    return None


def bake_root(obj, modifier):
    """The folder of a modifier's disk bake: (folder, True when it holds a folder per baked
    zone). A Pyro Simulation's Bake node writes into a folder of its own; an older Pyro
    Simulation without one baked its zones into the modifier's folder."""
    root = bpy.path.abspath(modifier.bake_directory or bake_folder(obj, modifier))
    bake = pyro_bake(modifier)
    if bake is None:
        return root, True
    if bake.use_custom_path and bake.directory:
        return bpy.path.abspath(bake.directory), False
    return os.path.join(root, str(bake.bake_id)), False


def bake_progress(obj, modifier):
    """Frames of a modifier's disk bake: (frames written, last frame written, seconds per frame
    or None, seconds since the last frame was written or None). Blender writes one meta file per
    frame and per baked node; a frame counts once every baked node has it."""
    root, per_zone = bake_root(obj, modifier)
    counts = []
    times = []
    last = None
    zones = [root]
    if per_zone:
        try:
            zones = [entry.path for entry in os.scandir(root) if entry.is_dir()]
        except OSError:
            return 0, None, None, None
    for zone in zones:
        meta = os.path.join(zone, "meta")
        try:
            files = [entry for entry in os.scandir(meta) if entry.name.endswith(".json")]
        except OSError:
            files = []
        counts.append(len(files))
        for entry in files:
            try:
                frame = int(entry.name.split("_")[0])
            except ValueError:
                continue
            last = frame if last is None else max(last, frame)
            times.append(entry.stat().st_mtime)
    done = min(counts) if counts else 0
    if len(times) < 2:
        return done, last, None, (time.time() - max(times)) if times else None
    per_frame = (max(times) - min(times)) / max(1, done - 1)
    return done, last, per_frame, time.time() - max(times)


def bake_state(obj, scene):
    """(frames wanted, frames written, last frame written, baking, minutes left) of an object's
    Pyro Simulation (or else Pyro Particles) bake; baking means frames are still being
    written."""
    wanted = scene.frame_end - scene.frame_start + 1
    done, last, per_frame, idle = 0, None, None, None
    for modifier in (simulation_modifiers(obj) or particle_modifiers(obj))[:1]:
        done, last, per_frame, idle = bake_progress(obj, modifier)
    if obj.name == _job.get("object") and _interface_locked():
        baking = True  # The bake job this session started is still running.
    else:
        # A bake that stopped writing for much longer than a frame takes has ended: Blender
        # tells scripts little about its bake jobs, and after Esc it keeps the frames so far
        # as the bake.
        baking = (obj.name in _baking and done < wanted and idle is not None
                  and idle < max(30.0, 3.0 * (per_frame or 0.0)))
    left = per_frame * (wanted - done) / 60.0 if baking and per_frame else None
    return wanted, done, last, baking, left


_baking = set()  # Names of objects whose bake this session started.
_queue = []  # (object, modifier, bake id) waiting to bake: one bake job runs at a time.
_job = {}  # The bake job this session runs: "object", its object's name.
SAVED_CACHE = "pyro_simulation_cache"  # On an object while it bakes: its Simulation Cache.


def _interface_locked():
    """Blender locks the interface while a bake job runs."""
    try:
        return bool(bpy.context.window_manager.is_interface_locked)
    except AttributeError:
        return False


def prepare_bake(obj):
    """Set an object up for its Pyro bakes: to disk, over the scene's frames. A Pyro
    Simulation bakes its Bake node through Pyro Bake Prep (only the grids chosen in its Bake
    panel), without keeping the simulated frames in memory meanwhile; Pyro Particles bakes its
    Simulation Zone. Returns [(modifier, bake entry)]."""
    for modifier in pyro_modifiers(obj):
        modifier.bake_target = "DISK"
        modifier.bake_directory = bake_folder(obj, modifier)
    if any(pyro_bake(m) is None for m in simulation_modifiers(obj)) or any(
            not zone_bakes(m) for m in particle_modifiers(obj)):
        bpy.context.view_layer.update()  # Fills in the modifiers' bake entries.
    jobs = []
    for modifier in simulation_modifiers(obj):
        bake = pyro_bake(modifier)
        if bake is None:
            continue
        bake.bake_mode = "ANIMATION"
        bake.use_custom_simulation_frame_range = False
        baking = modifier_input(modifier, BAKE_PREP_INPUT)
        if baking is not None:
            baking.value = True
        jobs.append((modifier, bake))
    if jobs and SAVED_CACHE not in obj:
        # Each frame goes to disk as it is simulated; keeping them all in memory as well only
        # costs memory.
        obj[SAVED_CACHE] = obj.use_simulation_cache
        obj.use_simulation_cache = False
    for modifier in particle_modifiers(obj):
        jobs.extend((modifier, bake) for bake in zone_bakes(modifier))
    return jobs


def finish_bake(obj):
    """After an object's bake, or when it is deleted: the simulation evaluates as before (a
    baked Bake node plays its bake whatever comes before it)."""
    for modifier in simulation_modifiers(obj):
        baking = modifier_input(modifier, BAKE_PREP_INPUT)
        if baking is not None and baking.value:
            baking.value = False
    if SAVED_CACHE in obj:
        obj.use_simulation_cache = bool(obj[SAVED_CACHE])
        del obj[SAVED_CACHE]


def bake_one(obj, modifier_name, bake_id, invoke, override):
    """Bake one bake entry of an object's modifier: as a job (`invoke`, returns once it has
    started) or now."""
    args = dict(session_uid=obj.session_uid, modifier_name=modifier_name, bake_id=bake_id)
    with bpy.context.temp_override(object=obj, active_object=obj, **override):
        if invoke:
            return bpy.ops.object.geometry_node_bake_single("INVOKE_DEFAULT", **args)
        return bpy.ops.object.geometry_node_bake_single(**args)


def bake_object(obj, invoke, override):
    """Bake all of an object's Pyro bakes now (the job route queues them instead)."""
    result = {"CANCELLED"}
    for modifier, bake in prepare_bake(obj):
        result = bake_one(obj, modifier.name, bake.bake_id, invoke, override)
    return result


def queue_bakes(objects):
    """Queue every Pyro bake of the objects as (object, modifier, bake id): one job at a time."""
    _queue[:] = []
    for obj in objects:
        _queue.extend((obj.name, modifier.name, bake.bake_id)
                      for modifier, bake in prepare_bake(obj))
        finish_bake(obj)


def start_next_bake():
    """Start the next queued bake job. Returns True once one runs."""
    wm = bpy.context.window_manager
    scene = bpy.context.scene
    while _queue:
        name, modifier_name, bake_id = _queue.pop(0)
        obj = scene.objects.get(name)
        if obj is None:
            continue
        window = bpy.context.window or (wm.windows[0] if wm.windows else None)
        override = {"window": window} if window is not None else {}
        scene.frame_set(scene.frame_start)
        prepare_bake(obj)
        result = bake_one(obj, modifier_name, bake_id, True, override)
        if result & {"RUNNING_MODAL", "FINISHED"}:
            _job["object"] = obj.name
            return True
        finish_bake(obj)
    return False


def redraw_while_baking():
    """Timer: redraw the Pyro panels while a bake writes frames, so its progress updates; once
    a bake job ends, put its object back as it was and start the next queued object's."""
    scene = bpy.context.scene
    if _job and not _interface_locked():
        obj = scene.objects.get(_job.pop("object"))
        if obj is not None:
            finish_bake(obj)
        start_next_bake()
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {"VIEW_3D", "PROPERTIES"}:
                area.tag_redraw()
    active = [name for name in _baking
              if name in scene.objects and bake_state(scene.objects[name], scene)[3]]
    if not active and not _queue and not _job:
        _baking.clear()
        return None
    return 1.0


def preset_table(group):
    raw = group.get(PRESET_TABLE) if group is not None else None
    return json.loads(raw) if raw else None


def modifier_input(modifier, name):
    for item in modifier.node_group.interface.items_tree:
        if getattr(item, "in_out", None) == "INPUT" and item.name == name:
            return getattr(modifier.properties.inputs, item.identifier, None)
    return None


def load_preset(obj, modifier, force=False):
    """Copy the chosen preset's values into the modifier's inputs, if it changed since the last
    time (or `force`). Returns True when it loaded values."""
    table = preset_table(modifier.node_group)
    menu = modifier_input(modifier, "Preset") if table is not None else None
    if menu is None:
        return False
    chosen = menu.value
    key = str(modifier.persistent_uid)
    applied = obj.get(APPLIED)
    applied = applied.to_dict() if applied is not None else {}
    if applied.get(key) == chosen and not force:
        return False
    applied[key] = chosen
    obj[APPLIED] = applied
    if chosen not in table:  # Custom: keep the values.
        return False
    for name, value in table[chosen].items():
        target = modifier_input(modifier, name)
        if target is not None:
            target.value = value
    return True


@persistent
def load_changed_presets(scene, depsgraph):
    for update in depsgraph.updates:
        obj = update.id.original if isinstance(update.id, bpy.types.Object) else None
        if obj is None:
            continue
        for modifier in pyro_modifiers(obj):
            load_preset(obj, modifier)
        keep_bake_animated(obj)


def keep_bake_animated(obj):
    """A new Pyro Simulation's Bake node would bake one frame (Blender's default for a Bake
    node) if baked with Blender's own Bake button; make it bake the frame range."""
    for modifier in simulation_modifiers(obj):
        bake = pyro_bake(modifier)
        if bake is not None and bake.bake_mode != "ANIMATION":
            bake.bake_mode = "ANIMATION"


def chosen_objects(operator, context):
    """The operator's objects: the active one (from the modifier tab), or the selected."""
    if operator.active_only:
        return simulations([context.object] if context.object is not None else [])
    return simulations(context.selected_objects)


def can_bake(context):
    return bool(simulations(context.selected_objects)
                or simulations([context.object] if context.object is not None else []))


class PYRO_OT_bake(bpy.types.Operator):
    """Bake the Pyro simulations and particles of the selected objects over the scene's frame
    range, to a pyro_bake folder next to the .blend file, keeping the grids chosen in the Pyro
    Simulation's Bake panel. Playback then reads the bake"""

    bl_idname = "pyro.bake"
    bl_label = "Bake Pyro"
    bl_options = {"REGISTER"}

    active_only: bpy.props.BoolProperty(
        name="Active Object Only", description="Bake the active object, not the selected ones",
        default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return can_bake(context)

    def execute(self, context):
        if not bpy.data.is_saved:
            self.report({"ERROR"}, "Save the .blend file first: the bake goes in a folder "
                                   "next to it")
            return {"CANCELLED"}
        objects = chosen_objects(self, context)
        if not objects:
            self.report({"ERROR"}, "Select objects with a Pyro Simulation")
            return {"CANCELLED"}
        if _job or _interface_locked():
            self.report({"ERROR"}, "A bake is running: wait for it, or press Esc to stop it")
            return {"CANCELLED"}
        scene = context.scene
        if context.window is not None and not bpy.app.background:
            # Runs as a job with a progress bar; Esc stops it. The Pyro tab follows its frames
            # and starts the next object's bake when one ends.
            _baking.update(obj.name for obj in objects)
            queue_bakes(objects)
            if not start_next_bake():
                return {"CANCELLED"}
            if not bpy.app.timers.is_registered(redraw_while_baking):
                bpy.app.timers.register(redraw_while_baking, first_interval=1.0)
            return {"FINISHED"}
        result = {"CANCELLED"}
        for obj in objects:
            scene.frame_set(scene.frame_start)
            try:
                result = bake_object(obj, False, {})
            finally:
                finish_bake(obj)
        scene.frame_set(scene.frame_start)
        return result


class PYRO_OT_delete_bake(bpy.types.Operator):
    """Delete the selected objects' Pyro bake, so the simulation runs again with any new
    settings"""

    bl_idname = "pyro.delete_bake"
    bl_label = "Delete Bake"
    bl_options = {"REGISTER"}

    active_only: bpy.props.BoolProperty(
        name="Active Object Only", description="The active object, not the selected ones",
        default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return can_bake(context)

    def execute(self, context):
        objects = chosen_objects(self, context)
        if not objects:
            self.report({"ERROR"}, "Select objects with a Pyro Simulation")
            return {"CANCELLED"}
        if _job.get("object") in {obj.name for obj in objects} and _interface_locked():
            self.report({"ERROR"}, "It is still baking: press Esc first")
            return {"CANCELLED"}
        names = {obj.name for obj in objects}
        _baking.difference_update(names)
        _queue[:] = [entry for entry in _queue if entry[0] not in names]
        for obj in objects:
            finish_bake(obj)
        # Deletes every bake of their node modifiers: the Bake node's, and the simulation
        # zones' of a bake made before the Bake node existed.
        with context.temp_override(selected_objects=objects, active_object=objects[0]):
            result = bpy.ops.object.simulation_nodes_cache_delete(selected=True)
        context.scene.frame_set(context.scene.frame_start)
        return result


class PYRO_OT_show_flames(bpy.types.Operator):
    """Show the smoke lit and the flames glowing: Material Preview, with sharper volumes and
    shadows in the smoke"""

    bl_idname = "pyro.show_flames"
    bl_label = "Show Flames"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        eevee = context.scene.eevee
        eevee.volumetric_tile_size = "4"
        eevee.use_volumetric_shadows = True
        eevee.volumetric_end = max(eevee.volumetric_end, 200.0)
        screen = context.screen
        for area in screen.areas if screen else ():
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"
        return {"FINISHED"}


def draw_bake_buttons(layout, scene, objects, active_only):
    """Bake and Delete Bake, and how far each object's bake got."""
    row = layout.row(align=True)
    row.scale_y = 1.4
    row.operator(PYRO_OT_bake.bl_idname, icon="RENDER_ANIMATION").active_only = active_only
    row.operator(PYRO_OT_delete_bake.bl_idname, icon="TRASH").active_only = active_only
    for obj in objects[:3]:
        wanted, done, last, baking, left = bake_state(obj, scene)
        if baking:
            col = layout.column(align=True)
            col.label(text=f"{obj.name}: baking, {done} of {wanted} frames"
                      + (f", about {left:.0f} min left" if left is not None else ""),
                      icon="TIME")
            col.label(text="Esc stops it; the frames so far stay as the bake.")
        elif any(entry[0] == obj.name for entry in _queue):
            layout.label(text=f"{obj.name}: waiting to bake", icon="TIME")
        elif done and done < wanted:
            col = layout.column(align=True)
            col.alert = True
            col.label(text=f"{obj.name}: only {done} of {wanted} frames baked", icon="ERROR")
            col.label(text=f"The bake was stopped: playback ends at frame {last}.")
            col.label(text="Delete Bake, then Bake again for every frame.")
        elif done:
            layout.label(text=f"{obj.name}: all {done} frames baked", icon="CHECKMARK")


def draw_modifier_tab(self, context):
    """Under the modifiers in the Properties editor: Bake and Delete Bake for the object's
    Pyro Simulation, whose Bake panel chooses what the bake keeps."""
    obj = context.object
    if obj is None or not (simulation_modifiers(obj) or particle_modifiers(obj)):
        return
    box = self.layout.box()
    box.label(text="Pyro Bake", icon="FILE_CACHE")
    scene = context.scene
    row = box.row(align=True)
    row.prop(scene, "frame_start", text="Start")
    row.prop(scene, "frame_end", text="End")
    if not bpy.data.is_saved:
        box.label(text="Save the .blend file first", icon="ERROR")
    draw_bake_buttons(box, scene, [obj], True)
    box.label(text="Keeps the grids chosen in the Pyro Simulation's Bake panel", icon="INFO")


class VIEW3D_PT_pyro(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Pyro"
    bl_label = "Pyro"

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        box = layout.box()
        box.label(text="View", icon="LIGHT_SUN")
        box.operator(PYRO_OT_show_flames.bl_idname, icon="SHADING_TEXTURE")
        box.label(text="Solid view: flames show as orange shapes")

        box = layout.box()
        box.label(text="Bake", icon="FILE_CACHE")
        selected = simulations(context.selected_objects)
        if not selected:
            box.label(text="Select objects with a Pyro Simulation or Particles")
        else:
            box.label(text=", ".join(obj.name for obj in selected[:3])
                      + (" ..." if len(selected) > 3 else ""))
        row = box.row(align=True)
        row.prop(scene, "frame_start", text="Start")
        row.prop(scene, "frame_end", text="End")
        if not bpy.data.is_saved:
            box.label(text="Save the .blend file first", icon="ERROR")
        else:
            box.label(text="Into a pyro_bake folder next to the file")
        draw_bake_buttons(box, scene, selected, False)
        col = box.column(align=True)
        col.label(text="Happy with it? Bake, then play or render.")
        col.label(text="What is kept: the modifier's Bake panel.")
        col.label(text="To change settings, delete the bake first.")
        col.label(text="Played frames stay in memory, baked or not.", icon="INFO")
        col.label(text="To use less: Speed panel, Store Velocity off,")
        col.label(text="Open Borders, Smoke Fade.")


CLASSES = (PYRO_OT_bake, PYRO_OT_delete_bake, PYRO_OT_show_flames, VIEW3D_PT_pyro)


def register():
    for cls in CLASSES:
        # A copy loaded earlier (from scripts/startup, or by a test) gives way to this one.
        existing = cls.__mro__[1].bl_rna_get_subclass_py(cls.__name__)
        if existing is not None:
            bpy.utils.unregister_class(existing)
        bpy.utils.register_class(cls)
    handlers = bpy.app.handlers.depsgraph_update_post
    for old in [h for h in handlers if getattr(h, "__name__", "") == "load_changed_presets"]:
        handlers.remove(old)
    handlers.append(load_changed_presets)
    modifiers_panel = getattr(bpy.types, "DATA_PT_modifiers", None)
    if modifiers_panel is not None:
        for old in [f for f in getattr(modifiers_panel.draw, "_draw_funcs", ())
                    if getattr(f, "__name__", "") == "draw_modifier_tab"]:
            modifiers_panel.remove(old)
        modifiers_panel.append(draw_modifier_tab)


def unregister():
    if bpy.app.timers.is_registered(redraw_while_baking):
        bpy.app.timers.unregister(redraw_while_baking)
    modifiers_panel = getattr(bpy.types, "DATA_PT_modifiers", None)
    if modifiers_panel is not None:
        modifiers_panel.remove(draw_modifier_tab)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    handlers = bpy.app.handlers.depsgraph_update_post
    for old in [h for h in handlers if getattr(h, "__name__", "") == "load_changed_presets"]:
        handlers.remove(old)


if __name__ == "__main__":
    register()
