import bpy
import bmesh
import math
import os
import random
import sys
from mathutils import Vector, noise

OUT = sys.argv[sys.argv.index("--") + 1]
random.seed(11)


def lin(code):
    def ch(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return tuple(ch(int(code[i:i + 2], 16) / 255) for i in (0, 2, 4)) + (1.0,)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        scene.cycles.device = "GPU"
    except TypeError:
        scene.cycles.device = "CPU"
    scene.cycles.samples = 160
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 2400
    scene.render.resolution_y = 1600
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Punchy"
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 90
    return scene


def height(x, y):
    p = Vector((x * 0.024 + 3.1, y * 0.024, 0.0))
    ridge = noise.ridged_multi_fractal(p, 0.95, 2.05, 7, 1.0, 2.0, noise_basis="PERLIN_NEW")
    hills = noise.fractal(Vector((x * 0.06, y * 0.06, 3.0)), 0.7, 2.0, 5, noise_basis="PERLIN_NEW")
    back = max(0.0, min(1.0, (y - 24.0) / 50.0))
    peak = math.exp(-(((x - 10.0) * 0.028) ** 2) - ((y - 88.0) * 0.035) ** 2)
    lake = math.exp(-((x * 0.045) ** 2) - ((y + 2.0) * 0.08) ** 2)
    h = ridge * 12.0 * back ** 1.4 + peak * 20.0 + hills * 1.3 + 0.6 - lake * 4.2
    side = abs(x) / 60.0
    return h + side ** 2 * 14.0 * (0.4 + back)


def terrain():
    mesh = bpy.data.meshes.new("Terrain")
    obj = bpy.data.objects.new("Terrain", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=520, y_segments=420, size=1.0)
    for v in bm.verts:
        x = v.co.x * 130.0
        y = v.co.y * 105.0 + 70.0
        v.co = Vector((x, y, height(x, y)))
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    m = bpy.data.materials.new("Ground")
    m.use_nodes = True
    t = m.node_tree
    bsdf = t.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.85
    geo = t.nodes.new("ShaderNodeNewGeometry")
    sep = t.nodes.new("ShaderNodeSeparateXYZ")
    t.links.new(geo.outputs["Position"], sep.inputs["Vector"])
    nsep = t.nodes.new("ShaderNodeSeparateXYZ")
    t.links.new(geo.outputs["Normal"], nsep.inputs["Vector"])
    jitter = t.nodes.new("ShaderNodeTexNoise")
    jitter.inputs["Scale"].default_value = 0.35
    jitter.inputs["Detail"].default_value = 6.0
    t.links.new(geo.outputs["Position"], jitter.inputs["Vector"])
    hj = t.nodes.new("ShaderNodeMath")
    hj.operation = "MULTIPLY_ADD"
    hj.inputs[1].default_value = 3.5
    t.links.new(jitter.outputs["Fac"], hj.inputs[0])
    t.links.new(sep.outputs["Z"], hj.inputs[2])
    hmap = t.nodes.new("ShaderNodeMapRange")
    hmap.inputs["From Min"].default_value = 0.0
    hmap.inputs["From Max"].default_value = 17.0
    t.links.new(hj.outputs[0], hmap.inputs["Value"])
    hramp = t.nodes.new("ShaderNodeValToRGB")
    els = hramp.color_ramp.elements
    els[0].position = 0.0
    els[0].color = lin("3d5a1e")
    els[1].position = 0.3
    els[1].color = lin("4f6b2a")
    for pos, code in ((0.42, "5f5a55"), (0.58, "6e6a66"), (0.66, "eef1f5")):
        e = els.new(pos)
        e.color = lin(code)
    t.links.new(hmap.outputs["Result"], hramp.inputs["Fac"])
    steep = t.nodes.new("ShaderNodeMapRange")
    steep.inputs["From Min"].default_value = 0.72
    steep.inputs["From Max"].default_value = 0.86
    t.links.new(nsep.outputs["Z"], steep.inputs["Value"])
    rock = t.nodes.new("ShaderNodeMix")
    rock.data_type = "RGBA"
    t.links.new(steep.outputs["Result"], rock.inputs["Factor"])
    rock.inputs["A"].default_value = lin("57524e")
    t.links.new(hramp.outputs["Color"], rock.inputs["B"])
    grain = t.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 4.0
    grain.inputs["Detail"].default_value = 10.0
    t.links.new(geo.outputs["Position"], grain.inputs["Vector"])
    gr = t.nodes.new("ShaderNodeMapRange")
    gr.inputs["To Min"].default_value = 0.75
    gr.inputs["To Max"].default_value = 1.15
    t.links.new(grain.outputs["Fac"], gr.inputs["Value"])
    mul = t.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    t.links.new(rock.outputs["Result"], mul.inputs["A"])
    comb = t.nodes.new("ShaderNodeCombineColor")
    for ch in ("Red", "Green", "Blue"):
        t.links.new(gr.outputs["Result"], comb.inputs[ch])
    t.links.new(comb.outputs["Color"], mul.inputs["B"])
    t.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])
    bump = t.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    t.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    t.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    obj.data.materials.append(m)
    return obj


def lake():
    bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 60, -0.9))
    water = bpy.context.active_object
    m = bpy.data.materials.new("Water")
    m.use_nodes = True
    t = m.node_tree
    bsdf = t.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = lin("0d2733")
    bsdf.inputs["Roughness"].default_value = 0.035
    bsdf.inputs["IOR"].default_value = 1.33
    ripples = t.nodes.new("ShaderNodeTexWave")
    ripples.bands_direction = "Y"
    ripples.inputs["Scale"].default_value = 1.4
    ripples.inputs["Distortion"].default_value = 9.0
    ripples.inputs["Detail"].default_value = 4.0
    bump = t.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    t.links.new(ripples.outputs["Fac"], bump.inputs["Height"])
    t.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    water.data.materials.append(m)


def pines(terrain_obj):
    bark = bpy.data.materials.new("Pine")
    bark.use_nodes = True
    bark.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = lin("1d3318")
    bark.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
    bpy.ops.mesh.primitive_cone_add(vertices=7, radius1=1.0, radius2=0.0, depth=1.0, location=(0, 0, 0.5))
    cone = bpy.context.active_object
    cone.data.materials.append(bark)
    placed = 0
    tries = 0
    while placed < 420 and tries < 20000:
        tries += 1
        x = random.uniform(-60.0, 60.0)
        y = random.uniform(6.0, 30.0)
        h = height(x, y)
        if h < 0.2 or h > 7.5:
            continue
        dz = height(x + 0.5, y) - h
        if abs(dz) > 0.9:
            continue
        tree = cone.copy()
        tree.data = cone.data
        s = random.uniform(0.55, 1.1) * (1.0 + y / 40.0)
        tree.scale = (s * 0.42, s * 0.42, s * random.uniform(1.6, 2.4))
        tree.location = (x, y, h - 0.1)
        bpy.context.scene.collection.objects.link(tree)
        placed += 1
    bpy.data.objects.remove(cone)


def sky(scene):
    world = bpy.data.worlds.new("Sky")
    scene.world = world
    world.use_nodes = True
    t = world.node_tree
    bg = t.nodes["Background"]
    s = t.nodes.new("ShaderNodeTexSky")
    s.sky_type = "MULTIPLE_SCATTERING"
    s.sun_elevation = math.radians(float(os.environ.get("SUN_ELEV", "6")))
    s.sun_rotation = math.radians(float(os.environ.get("SUN_ROT", "175")))
    s.altitude = 300.0
    s.air_density = 1.4
    s.aerosol_density = 2.2
    t.links.new(s.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = float(os.environ.get("SKY_STRENGTH", "0.3"))


def camera(scene):
    cam = bpy.data.cameras.new("Cam")
    cam.lens = 27
    obj = bpy.data.objects.new("Cam", cam)
    scene.collection.objects.link(obj)
    obj.location = (0.0, -24.0, 4.2)
    direction = Vector((0.0, 60.0, 15.0)) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = obj


scene = reset()
t = terrain()
lake()
pines(t)
sky(scene)
camera(scene)
scene.render.filepath = os.path.join(OUT, "golden-valley.jpg")
bpy.ops.render.render(write_still=True)
print("rendered golden-valley")
