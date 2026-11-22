# SPDX-License-Identifier: GPL-2.0-or-later
"""Look for stray flame or smoke far from the plume in a saved scene, to track down glitches.

    blender -b YOUR.blend --python pyro_glitch_check.py -- [--frames 60] [--threshold 0.001]
        [--object NAME] [--set "Batch GPU Work=0" ...]

Plays the scene from its first frame. Every 5 frames it meshes the flame and the density grids
of each object with a Pyro Simulation modifier at a low threshold, and prints how many vertices
each has, their bounds, and how many lie far (more than `--margin` world units) from the
density above a visible level, as one JSON line. Then it replays every 5th frame from the
cache, as playback does, and prints the same, so a difference between "sim" and "replay" lines
shows frames that change after they were simulated.

Run it once as is and once per suspect with an environment variable that switches a new code
path off (MANTA_FUSED_ADVECT=0, MANTA_GPU_FUSE_SUBMITS=0, MANTA_GAS_FAST_VDB=0) or with --set
for a Speed panel setting; the variant whose stray counts drop to zero names the cause.
"""

from __future__ import annotations

import argparse
import json
import sys

import bpy
import numpy as np

SIMULATION = "Pyro Simulation"


KINDS = ("flame", "density", "visible")


def probe_group(threshold, visible):
    """Meshes of flame and density at `threshold` and of density at `visible`, joined, with an
    integer point attribute 'kind' (the index in KINDS)."""
    group = bpy.data.node_groups.new("Glitch Probe", "GeometryNodeTree")
    group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = group.nodes, group.links
    group_in = nodes.new("NodeGroupInput")
    group_out = nodes.new("NodeGroupOutput")
    join = nodes.new("GeometryNodeJoinGeometry")
    for kind, (grid, level) in enumerate((("flame", threshold), ("density", threshold),
                                          ("density", visible))):
        get = nodes.new("GeometryNodeGetNamedGrid")
        get.inputs["Name"].default_value = grid
        mesh = nodes.new("GeometryNodeGridToMesh")
        mesh.inputs["Threshold"].default_value = level
        store = nodes.new("GeometryNodeStoreNamedAttribute")
        store.data_type = "INT"
        store.inputs["Name"].default_value = "kind"
        store.inputs["Value"].default_value = kind
        links.new(group_in.outputs[0], get.inputs["Volume"])
        links.new(get.outputs["Grid"], mesh.inputs["Grid"])
        links.new(mesh.outputs[0], store.inputs["Geometry"])
        links.new(store.outputs["Geometry"], join.inputs[0])
    links.new(join.outputs[0], group_out.inputs[0])
    return group


def vertices(obj):
    """World positions of the probe's points, by kind."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    count = len(mesh.vertices)
    co = np.empty(count * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    kind = np.zeros(count, dtype=np.int32)
    attribute = mesh.attributes.get("kind")
    if attribute is not None and count:
        attribute.data.foreach_get("value", kind)
    matrix = np.array(evaluated.matrix_world)
    evaluated.to_mesh_clear()
    world = (matrix @ np.c_[co.reshape(-1, 3), np.ones(count)].T).T[:, :3]
    return {name: world[kind == index] for index, name in enumerate(KINDS)}


def bounds(points):
    if not len(points):
        return None
    return [round(float(v), 2) for v in (*points.min(0), *points.max(0))]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="pyro_glitch_check.py")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--visible", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--object", default=None)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args(argv)

    scene = bpy.context.scene
    targets = []
    for obj in scene.objects:
        if args.object and obj.name != args.object:
            continue
        for modifier in obj.modifiers:
            if (modifier.type == "NODES" and modifier.node_group is not None
                    and modifier.node_group.name.split(".")[0] == SIMULATION):
                targets.append((obj, modifier))
    if not targets:
        print("No object with a Pyro Simulation modifier found")
        sys.exit(1)
    for obj, modifier in targets:
        for assignment in args.set:
            name, _, text = assignment.partition("=")
            for item in modifier.node_group.interface.items_tree:
                if getattr(item, "in_out", None) == "INPUT" and item.name == name.strip():
                    target = getattr(modifier.properties.inputs, item.identifier)
                    current = target.value
                    target.value = (text.strip() not in ("0", "false", "False", "")
                                    if isinstance(current, bool) else
                                    type(current)(text) if isinstance(current, (int, float))
                                    else text.strip())
        modifier.bake_target = "PACKED"

    # A probe after the simulation, on every simulated object. Modifiers after it on the
    # stack would hide the grids, so it goes last.
    probe = probe_group(args.threshold, args.visible)
    for obj, _modifier in targets:
        obj.modifiers.new("Glitch Probe", "NODES").node_group = probe

    def measure(obj, frame, phase):
        result = {"phase": phase, "object": obj.name, "frame": frame}
        points = vertices(obj)
        visible = points["visible"]
        for grid in ("flame", "density"):
            p = points[grid]
            result[grid] = {"vertices": len(p), "bounds": bounds(p)}
            if len(p) and len(visible):
                low = visible.min(0) - args.margin
                high = visible.max(0) + args.margin
                stray = np.any((p < low) | (p > high), axis=1)
                result[grid]["stray"] = int(stray.sum())
        result["visible_bounds"] = bounds(visible)
        result["messages"] = [w.message[:90] for _o, m in targets for w in m.node_warnings]
        print(json.dumps(result), flush=True)

    start = scene.frame_start
    for frame in range(start, start + args.frames):
        scene.frame_set(frame)
        if (frame - start) % 5 == 4:
            for obj, _modifier in targets:
                measure(obj, frame, "sim")
    for frame in range(start + 4, start + args.frames, 5):
        scene.frame_set(frame)
        for obj, _modifier in targets:
            measure(obj, frame, "replay")


main()
