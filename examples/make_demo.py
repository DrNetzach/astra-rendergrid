"""Blender script: create a small animated, self-contained 'Meridian' armillary."""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def material(name, rgba, metal=0.0, rough=0.35):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgba, 1)
    m.use_nodes = True
    shader = m.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = m.diffuse_color
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Metallic"].default_value = metal
    return m


def finish(name, mat):
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    for face in obj.data.polygons:
        face.use_smooth = True
    return obj


def look(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def light(name, xyz, color, watts, size):
    bpy.ops.object.light_add(type="AREA", location=xyz)
    obj = bpy.context.object
    obj.name = name
    obj.data.color = color
    obj.data.energy = watts
    obj.data.shape = "DISK"
    obj.data.size = size
    look(obj, (0, 0, 1.6))


def build(target):
    if target.suffix.lower() != ".blend" or target.exists():
        raise ValueError("choose a new .blend destination, not an existing file")
    target.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False  # demo only; also works without optional denoisers
    scene.render.fps = 24
    scene.frame_start, scene.frame_end = 1, 96
    scene.render.resolution_x, scene.render.resolution_y = 960, 540
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Ambient")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.18, 0.25, 0.32, 1)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.40
    bronze = material("Brushed brass", (0.53, 0.28, 0.09), 0.8, 0.29)
    patina = material("Turquoise enamel", (0.015, 0.34, 0.36), 0.55, 0.26)
    stone = material("Basalt", (0.065, 0.073, 0.076), 0.1, 0.47)
    floor = material("Gallery floor", (0.12, 0.17, 0.20), 0, 0.64)
    bpy.ops.mesh.primitive_plane_add(size=200)
    finish("Floor", floor)
    bpy.ops.mesh.primitive_cylinder_add(vertices=72, radius=1.6, depth=0.35, location=(0, 0, 0.175))
    plinth = finish("Plinth", stone)
    bev = plinth.modifiers.new("Chamfer", "BEVEL")
    bev.width, bev.segments = 0.08, 4
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.13, depth=0.51, location=(0, 0, 0.605))
    finish("Support", bronze)
    z = 2.0
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.55, location=(0, 0, z))
    finish("Globe", patina)
    for i, radius in enumerate((0.81, 0.99, 1.18)):
        rot = (math.radians(64 + i * 12), math.radians(i * 24), math.radians(i * 42))
        bpy.ops.mesh.primitive_torus_add(location=(0, 0, z), rotation=rot, major_segments=96,
                                         minor_segments=16, major_radius=radius, minor_radius=0.035)
        ring = finish(f"Meridian {i+1}", bronze if i != 1 else patina)
        ring.rotation_euler.z = rot[2]
        ring.keyframe_insert(data_path="rotation_euler", frame=1)
        ring.rotation_euler.z = rot[2] + (1 if i % 2 else -1) * math.pi * 0.85
        ring.keyframe_insert(data_path="rotation_euler", frame=97)
    light("Softbox", (1, -3, 6), (1, 0.87, 0.68), 690, 4.0)
    light("Edge", (-4, 2, 4), (0.44, 0.78, 1), 850, 3.0)
    light("Fill", (4, 3, 3.5), (1, 0.67, 0.34), 420, 3.0)
    bpy.ops.object.camera_add(location=(4.8, -6.9, 4.0))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 47
    look(scene.camera, (0, 0, 1.6))
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(target), check_existing=True)
    print("Created:", target)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) != 1:
        raise SystemExit("Usage: blender -b --python-exit-code 1 -P examples/make_demo.py -- run/meridian.blend")
    build(Path(args[0]).expanduser().resolve())
