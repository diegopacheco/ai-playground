import bpy
import sys
import os
import math
import random

ARGS = sys.argv[sys.argv.index("--") + 1:]
OUT = ARGS[0]
ONLY = ARGS[1] if len(ARGS) > 1 else "all"
MATS = {}


def lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb(code):
    return tuple(lin(int(code[i:i + 2], 16) / 255) for i in (0, 2, 4)) + (1.0,)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MATS.clear()


def mat(name, code, rough=0.5, metal=0.0, emit=None, strength=0.0):
    key = name + code
    if key in MATS:
        return MATS[key]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgb(code)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emit:
        bsdf.inputs["Emission Color"].default_value = rgb(emit)
        bsdf.inputs["Emission Strength"].default_value = strength
    MATS[key] = m
    return m


def active():
    return bpy.context.active_object


def finish(m, smooth=True, name=None):
    o = active()
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    for p in o.data.polygons:
        p.use_smooth = smooth
    o.data.materials.append(m)
    if name:
        o.name = name
    return o


def bevel(o, width, segments=3):
    mod = o.modifiers.new("bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    return o


def cylinder(m, loc, radius, depth, top=None, verts=48, rot=(0, 0, 0), smooth=True):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=radius, radius2=radius if top is None else top, depth=depth, location=loc, rotation=rot)
    return finish(m, smooth)


def cube(m, loc, half, rot=(0, 0, 0), name=None):
    bpy.ops.mesh.primitive_cube_add(size=2, location=loc, rotation=rot, scale=half)
    return finish(m, False, name)


def sphere(m, loc, scale, rot=(0, 0, 0), seg=32):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=seg // 2, radius=1, location=loc, rotation=rot, scale=scale)
    return finish(m, True)


def export(name):
    bpy.ops.object.select_all(action="SELECT")
    path = os.path.join(OUT, "models", name + ".glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_apply=True)
    print("exported", name)


def cycles(samples):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = samples
    s.cycles.use_denoising = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        s.cycles.device = "GPU"
    except Exception as e:
        print("gpu unavailable, using cpu", e)


def bake_texture(name, size, build):
    reset()
    cycles(1)
    bpy.ops.mesh.primitive_plane_add(size=2)
    plane = active()
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    build(nt, emit.inputs["Color"])
    img = bpy.data.images.new(name, size, size)
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = img
    nt.nodes.active = node
    plane.data.materials.append(m)
    bpy.context.view_layer.objects.active = plane
    plane.select_set(True)
    bpy.ops.object.bake(type="EMIT", margin=0)
    img.filepath_raw = os.path.join(OUT, "textures", name + ".jpg")
    img.file_format = "JPEG"
    img.save()
    print("exported", name)


def ramp(nt, stops):
    r = nt.nodes.new("ShaderNodeValToRGB")
    els = r.color_ramp.elements
    els[0].position = stops[0][0]
    els[0].color = rgb(stops[0][1])
    els[1].position = stops[-1][0]
    els[1].color = rgb(stops[-1][1])
    for pos, code in stops[1:-1]:
        e = els.new(pos)
        e.color = rgb(code)
    return r


def wood(nt, socket):
    coord = nt.nodes.new("ShaderNodeTexCoord")
    grain_map = nt.nodes.new("ShaderNodeMapping")
    grain_map.inputs["Scale"].default_value = (0.35, 9.0, 1.0)
    nt.links.new(coord.outputs["UV"], grain_map.inputs["Vector"])
    warp = nt.nodes.new("ShaderNodeTexNoise")
    warp.inputs["Scale"].default_value = 1.6
    warp.inputs["Detail"].default_value = 3.0
    nt.links.new(grain_map.outputs["Vector"], warp.inputs["Vector"])
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Y"
    wave.wave_profile = "SAW"
    wave.inputs["Scale"].default_value = 1.1
    wave.inputs["Distortion"].default_value = 2.2
    wave.inputs["Detail"].default_value = 2.0
    wave.inputs["Detail Scale"].default_value = 0.8
    nt.links.new(grain_map.outputs["Vector"], wave.inputs["Vector"])
    fine_map = nt.nodes.new("ShaderNodeMapping")
    fine_map.inputs["Scale"].default_value = (2.0, 120.0, 1.0)
    nt.links.new(coord.outputs["UV"], fine_map.inputs["Vector"])
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 4.0
    fine.inputs["Detail"].default_value = 2.0
    nt.links.new(fine_map.outputs["Vector"], fine.inputs["Vector"])
    a = nt.nodes.new("ShaderNodeMath")
    a.operation = "MULTIPLY_ADD"
    nt.links.new(wave.outputs["Fac"], a.inputs[0])
    a.inputs[1].default_value = 0.45
    nt.links.new(fine.outputs["Fac"], a.inputs[2])
    b = nt.nodes.new("ShaderNodeMath")
    b.operation = "MULTIPLY_ADD"
    nt.links.new(warp.outputs["Fac"], b.inputs[0])
    b.inputs[1].default_value = 0.25
    nt.links.new(a.outputs[0], b.inputs[2])
    r = ramp(nt, [(0.2, "2a170c"), (0.45, "4a2a16"), (0.62, "6a3e22"), (0.8, "7e4c2a")])
    nt.links.new(b.outputs[0], r.inputs["Fac"])
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.offset_frequency = 2
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 0.5
    brick.inputs["Row Height"].default_value = 0.125
    brick.inputs["Mortar Size"].default_value = 0.0025
    brick.inputs["Mortar Smooth"].default_value = 0.6
    brick.inputs["Bias"].default_value = 0.0
    brick.inputs["Color1"].default_value = (0.78, 0.78, 0.78, 1)
    brick.inputs["Color2"].default_value = (1.0, 1.0, 1.0, 1)
    brick.inputs["Mortar"].default_value = (0.25, 0.25, 0.25, 1)
    nt.links.new(coord.outputs["UV"], brick.inputs["Vector"])
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(r.outputs["Color"], mul.inputs[6])
    nt.links.new(brick.outputs["Color"], mul.inputs[7])
    nt.links.new(mul.outputs[2], socket)


def felt(nt, socket):
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 8.0
    nt.links.new(coord.outputs["UV"], noise.inputs["Vector"])
    broad = nt.nodes.new("ShaderNodeTexNoise")
    broad.inputs["Scale"].default_value = 6.0
    nt.links.new(coord.outputs["UV"], broad.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMath")
    mix.operation = "MULTIPLY_ADD"
    nt.links.new(broad.outputs["Fac"], mix.inputs[0])
    mix.inputs[1].default_value = 0.3
    nt.links.new(noise.outputs["Fac"], mix.inputs[2])
    r = ramp(nt, [(0.2, "123a37"), (0.55, "1d5450"), (0.9, "2a6a63")])
    nt.links.new(mix.outputs[0], r.inputs["Fac"])
    nt.links.new(r.outputs["Color"], socket)


def lamp():
    reset()
    brass = mat("brass", "c9a14a", 0.28, 1.0)
    black = mat("lamp_black", "1d1f24", 0.45, 0.4)
    cylinder(black, (0, 0, 0.15), 1.1, 0.3)
    bevel(active(), 0.08)
    cylinder(brass, (0, 0, 0.36), 0.25, 0.14)
    cylinder(brass, (0.55, 0, 2.3), 0.07, 4.2, rot=(0, math.radians(15), 0), verts=16)
    sphere(brass, (1.1, 0, 4.35), (0.16, 0.16, 0.16), seg=16)
    cylinder(brass, (2.2, 0, 4.6), 0.065, 2.4, rot=(0, math.radians(-75), 0), verts=16)
    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=1.0, radius2=0.35, depth=1.2, end_fill_type="NOTHING", location=(3.4, 0, 4.15), rotation=(0, math.radians(18), 0))
    shade = finish(black)
    mod = shade.modifiers.new("solid", "SOLIDIFY")
    mod.thickness = 0.05
    sphere(mat("bulb", "fff2d6", 0.2, 0.0, "ffd9a0", 12.0), (3.25, 0, 3.95), (0.32, 0.32, 0.32), seg=24)
    export("lamp")


def mug():
    reset()
    glaze = mat("glaze", "e8563f", 0.22)
    inside = mat("glaze_inside", "f4ede2", 0.25)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.62, depth=1.4, location=(0, 0, 0.7), end_fill_type="NOTHING")
    body = finish(glaze)
    mod = body.modifiers.new("solid", "SOLIDIFY")
    mod.thickness = 0.07
    cylinder(glaze, (0, 0, 0.03), 0.62, 0.06)
    cylinder(mat("coffee", "3b2414", 0.1), (0, 0, 1.12), 0.56, 0.02)
    cylinder(inside, (0, 0, 0.08), 0.56, 0.04)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.34, minor_radius=0.07, major_segments=48, minor_segments=12, location=(0.66, 0, 0.72), rotation=(math.radians(90), 0, 0))
    finish(glaze)
    cylinder(mat("coaster", "d8c3a0", 0.8), (0, 0, -0.03), 0.95, 0.06)
    export("mug")


def plant():
    reset()
    clay = mat("terracotta", "c2643a", 0.75)
    cylinder(clay, (0, 0, 0.55), 0.75, 1.1, top=0.95)
    cylinder(clay, (0, 0, 1.12), 1.02, 0.2)
    cylinder(mat("soil", "2e1f15", 0.95), (0, 0, 1.2), 0.9, 0.05)
    rnd = random.Random(5)
    greens = [mat("leaf_a", "5f9e6e", 0.55), mat("leaf_b", "7fbf86", 0.5), mat("leaf_c", "4d8a68", 0.6)]
    rings = [(9, 0.62, 45, 0.55), (7, 0.42, 30, 0.45), (5, 0.22, 15, 0.38), (3, 0.08, 5, 0.3)]
    for i, (count, radius, tilt, size) in enumerate(rings):
        for k in range(count):
            a = 2 * math.pi * k / count + i * 0.4
            x = math.cos(a) * radius
            y = math.sin(a) * radius
            sphere(greens[(k + i) % 3], (x, y, 1.45 + i * 0.12), (size * 0.42, size * 0.22, size), rot=(0, math.radians(tilt + rnd.uniform(-6, 6)), a), seg=20)
    export("plant")


def puzzle_box():
    reset()
    card = mat("box_card", "f1e6d0", 0.7)
    navy = mat("box_navy", "22305a", 0.6)
    base = cube(navy, (0, 0, 0.35), (2.9, 2.0, 0.35))
    bevel(base, 0.04)
    lid = cube(card, (0.35, 0.2, 0.9), (3.0, 2.1, 0.12), rot=(0, 0, math.radians(8)))
    bevel(lid, 0.05)
    bpy.ops.mesh.primitive_plane_add(size=2, location=(0.35, 0.2, 1.025), rotation=(0, 0, math.radians(8)), scale=(2.8, 1.9, 1))
    finish(mat("lid_picture", "ffffff", 0.35), False, "lid_picture")
    export("puzzle_box")


def sample_picture():
    reset()
    cycles(128)
    bpy.context.scene.cycles.use_denoising = True
    s = bpy.context.scene
    s.render.resolution_x = 1600
    s.render.resolution_y = 1066
    s.render.image_settings.file_format = "JPEG"
    s.render.image_settings.quality = 92
    s.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("sky")
    s.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(coord.outputs["Generated"], sep.inputs["Vector"])
    r = ramp(nt, [(0.48, "ffb27a"), (0.53, "ff8a7a"), (0.62, "b77fc9"), (0.8, "4f5fb8"), (1.0, "26306e")])
    nt.links.new(sep.outputs["Z"], r.inputs["Fac"])
    nt.links.new(r.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.2

    bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
    water = finish(mat("water", "2b3f7a", 0.04, 0.0))
    sun_mat = mat("sun", "ffe9b8", 0.5, 0.0, "ffd28a", 40.0)
    sphere(sun_mat, (0, 160, 16), (9, 9, 9))

    rnd = random.Random(21)
    ranges = [(150, "6a5aa8", 34, 7), (115, "8a6ab4", 26, 9), (80, "3c3f86", 20, 11)]
    for depth, code, height, count in ranges:
        m = mat("ridge" + code, code, 0.9)
        for i in range(count):
            x = -130 + i * (260 / (count - 1)) + rnd.uniform(-10, 10)
            h = height * rnd.uniform(0.6, 1.15)
            bpy.ops.mesh.primitive_cone_add(vertices=7, radius1=h * 1.4, radius2=0, depth=h, location=(x, depth, h / 2 - 1), rotation=(0, 0, rnd.uniform(0, 3)))
            finish(m, False)

    island = mat("island", "2f6b4f", 0.85)
    trunk = mat("trunk", "4a2f22", 0.8)
    pines = [mat("pine_a", "1f4f3f", 0.8), mat("pine_b", "2c6650", 0.8), mat("pine_c", "173d34", 0.8)]
    for cx, cy, rad in [(-34, 52, 18), (30, 44, 14)]:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1, location=(cx, cy, -0.2), scale=(rad, rad * 0.6, 2.4))
        finish(island, True)
        for k in range(int(rad * 1.6)):
            a = rnd.uniform(0, math.tau)
            d = rnd.uniform(0, rad * 0.75)
            x = cx + math.cos(a) * d
            y = cy + math.sin(a) * d * 0.55
            h = rnd.uniform(5, 11)
            cylinder(trunk, (x, y, 1.5), 0.3, 3, verts=8)
            for t in range(3):
                bpy.ops.mesh.primitive_cone_add(vertices=10, radius1=h * 0.32 * (1 - t * 0.22), radius2=0, depth=h * 0.55, location=(x, y, 2.5 + t * h * 0.22 + h * 0.2))
                finish(pines[(k + t) % 3], False)

    boat = mat("boat", "f3e3c4", 0.5)
    sail = mat("sail", "fff7ea", 0.6, 0.0, "ffcf9e", 0.6)
    cube(boat, (4, 30, 0.4), (3.2, 1.0, 0.45))
    cylinder(trunk, (4, 30, 4.2), 0.12, 7.2, verts=8)
    bpy.ops.mesh.primitive_cone_add(vertices=3, radius1=3.2, radius2=0, depth=6.2, location=(5.4, 30, 4.4), rotation=(0, 0, math.radians(90)), scale=(0.55, 1, 1))
    finish(sail, False)

    for i in range(26):
        x = rnd.uniform(-70, 70)
        y = rnd.uniform(95, 170)
        z = rnd.uniform(30, 70)
        sphere(mat("cloud", "ffd8c8", 1.0, 0.0, "ffb59a", 0.35), (x, y, z), (rnd.uniform(6, 14), 3, rnd.uniform(1.4, 2.6)), seg=16)

    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(82), 0, math.radians(180)))
    active().data.energy = 2.5
    active().data.color = (1.0, 0.72, 0.5)
    bpy.ops.object.camera_add(location=(0, -48, 9), rotation=(math.radians(84), 0, 0))
    cam = active()
    cam.data.lens = 34
    s.camera = cam
    s.render.filepath = os.path.join(OUT, "samples", "sunset-lake.jpg")
    bpy.ops.render.render(write_still=True)
    print("exported sample")


STEPS = {"wood": lambda: bake_texture("wood", 2048, wood), "felt": lambda: bake_texture("felt", 1024, felt), "lamp": lamp, "mug": mug, "plant": plant, "puzzle_box": puzzle_box, "sample": sample_picture}

for key, step in STEPS.items():
    if ONLY in ("all", key):
        step()
