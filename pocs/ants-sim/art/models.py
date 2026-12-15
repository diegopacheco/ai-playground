import bpy
import sys
import os
import math
import random

OUT = sys.argv[sys.argv.index("--") + 1]
MATS = {}
random.seed(7)


def lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def mat(code):
    if code in MATS:
        return MATS[code]
    m = bpy.data.materials.new("m_" + code)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    rgb = [lin(int(code[i:i + 2], 16) / 255) for i in (0, 2, 4)]
    bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1)
    bsdf.inputs["Roughness"].default_value = 0.5
    MATS[code] = m
    return m


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MATS.clear()


def save(name):
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, name + ".glb"), export_format="GLB", export_apply=True)
    print("exported", name)


def three(v):
    return (v, v, v) if isinstance(v, (int, float)) else v


def finish(code, smooth):
    o = bpy.context.active_object
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    for p in o.data.polygons:
        p.use_smooth = smooth
    o.data.materials.append(mat(code))
    return o


def ball(code, loc, scale, rot=(0, 0, 0), seg=16):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=max(6, seg // 2), radius=1, location=loc, rotation=rot, scale=three(scale))
    return finish(code, True)


def tube(code, loc, radius, depth, rot=(0, 0, 0), top=None, verts=10, smooth=True):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=radius, radius2=radius if top is None else top, depth=depth, location=loc, rotation=rot)
    return finish(code, smooth)


def box(code, loc, half, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=2, location=loc, rotation=rot, scale=half)
    o = finish(code, False)
    mod = o.modifiers.new("bevel", "BEVEL")
    mod.width = min(half) * 0.25
    mod.segments = 2
    return o


def rock(code, loc, scale, seed):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1, location=loc, scale=three(scale))
    o = bpy.context.active_object
    rnd = random.Random(seed)
    for v in o.data.vertices:
        f = 0.8 + rnd.random() * 0.35
        v.co = (v.co[0] * f, v.co[1] * f, v.co[2] * f)
    return finish(code, False)


def segment(code, a, b, radius, tip=None):
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)
    bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=radius, radius2=radius if tip is None else tip, depth=length, location=mid)
    o = bpy.context.active_object
    o.rotation_mode = "QUATERNION"
    from mathutils import Vector
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector((dx, dy, dz)).normalized())
    ball(code, b, radius * 0.95, seg=8)
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    return finish(code, True)


def limb(code, points, radius):
    for i in range(len(points) - 1):
        segment(code, points[i], points[i + 1], radius * (1 - i * 0.2))


def ant_body(gaster_scale, wings):
    BODY = "e8e8e8"
    LEG = "bdbdbd"
    EYE = "151515"
    ball(BODY, (0, 0.62 * gaster_scale, 0.32), (0.27 * gaster_scale, 0.42 * gaster_scale, 0.27 * gaster_scale))
    for i in range(3):
        tube("d0d0d0", (0, 0.5 * gaster_scale + i * 0.12 * gaster_scale, 0.32 + 0.02), 0.27 * gaster_scale * (0.92 - i * 0.25), 0.03, rot=(math.pi / 2, 0, 0), verts=16)
    ball(BODY, (0, 0.12, 0.3), (0.07, 0.08, 0.1))
    ball(BODY, (0, -0.12, 0.33), (0.12, 0.26, 0.11))
    ball(BODY, (0, -0.46, 0.38), (0.2, 0.18, 0.17))
    for s in (-1, 1):
        ball(EYE, (s * 0.15, -0.53, 0.44), (0.05, 0.06, 0.06), seg=10)
        segment("4a4a4a", (s * 0.06, -0.6, 0.3), (s * 0.02, -0.74, 0.28), 0.03, 0.008)
        limb(LEG, [(s * 0.09, -0.58, 0.48), (s * 0.18, -0.78, 0.66), (s * 0.24, -1.02, 0.5)], 0.022)
        for k, (y, spread) in enumerate(((-0.24, -0.35), (-0.12, 0.0), (0.0, 0.38))):
            limb(LEG, [(s * 0.1, y, 0.3), (s * 0.42, y + spread * 0.5, 0.48), (s * 0.68, y + spread, 0.0)], 0.03)
        if wings:
            ball("cfe4f2", (s * 0.32, 0.25, 0.47), (0.26, 0.5, 0.02), rot=(0, 0, s * 0.35), seg=12)


def ant():
    reset()
    ant_body(1.0, False)
    save("ant")


def queen():
    reset()
    ant_body(1.55, True)
    save("queen")


def spider():
    reset()
    ball("3a2618", (0, 0.55, 0.45), (0.5, 0.6, 0.42))
    ball("c0392b", (0, 0.62, 0.84), (0.2, 0.28, 0.05))
    ball("e8c07a", (0, 0.35, 0.83), (0.07, 0.07, 0.04), seg=8)
    ball("4b3020", (0, -0.25, 0.4), (0.32, 0.34, 0.24))
    for s in (-1, 1):
        for k, (ex, ez) in enumerate(((0.07, 0.56), (0.15, 0.53), (0.05, 0.62))):
            ball("101010", (s * ex, -0.52, ez), 0.045 if k else 0.06, seg=8)
        segment("2a1a10", (s * 0.08, -0.52, 0.32), (s * 0.08, -0.7, 0.2), 0.05, 0.015)
        for k, a in enumerate((-0.9, -0.35, 0.25, 0.85)):
            dx, dy = math.cos(a), math.sin(a)
            base = (s * 0.25, -0.25 + dy * 0.15, 0.4)
            knee = (s * (0.25 + 0.65 * dx), -0.25 + dy * 0.85, 0.95)
            foot = (s * (0.25 + 1.3 * dx), -0.25 + dy * 1.5, 0.0)
            limb("2e1d12", [base, knee, foot], 0.05)
    save("spider")


def beetle():
    reset()
    ball("1e6b4a", (0, 0.15, 0.4), (0.48, 0.66, 0.34))
    tube("0b2b1e", (0, 0.15, 0.5), 0.012, 1.25, rot=(math.pi / 2, 0, 0), verts=6)
    ball("143d2c", (0, -0.55, 0.33), (0.3, 0.22, 0.2))
    ball("0e1e18", (0, -0.85, 0.3), (0.2, 0.16, 0.15))
    for s in (-1, 1):
        ball("d4af37", (s * 0.14, -0.94, 0.36), 0.04, seg=8)
        segment("0e1e18", (s * 0.08, -0.98, 0.25), (s * 0.02, -1.15, 0.24), 0.04, 0.01)
        limb("0e1e18", [(s * 0.12, -0.95, 0.4), (s * 0.35, -1.3, 0.6), (s * 0.45, -1.55, 0.5)], 0.02)
        for y, spread in ((-0.5, -0.4), (-0.15, 0.05), (0.15, 0.5)):
            limb("0e1e18", [(s * 0.25, y, 0.25), (s * 0.65, y + spread * 0.5, 0.45), (s * 0.85, y + spread, 0.0)], 0.04)
    save("beetle")


def lizard():
    reset()
    GREEN = "5fa83a"
    DARK = "2f5e1c"
    for i in range(7):
        y = -0.9 + i * 0.3
        r = 0.28 - abs(i - 2) * 0.03
        ball(GREEN, (0, y, 0.3), (r, 0.24, r * 0.75))
        ball(DARK, (0, y, 0.3 + r * 0.65), (0.08, 0.1, 0.04), seg=8)
    for i in range(10):
        y = 1.1 + i * 0.22
        r = 0.18 * (1 - i / 11)
        ball(GREEN, (math.sin(i * 0.5) * 0.15, y, 0.25), (r, 0.16, r * 0.8), seg=10)
    ball(GREEN, (0, -1.25, 0.32), (0.25, 0.32, 0.18))
    ball("e6d27a", (0, -1.25, 0.24), (0.2, 0.3, 0.1))
    for s in (-1, 1):
        ball("f2c230", (s * 0.18, -1.3, 0.43), 0.07, seg=10)
        ball("101010", (s * 0.22, -1.33, 0.45), 0.035, seg=8)
        for y in (-0.6, 0.6):
            limb(GREEN, [(s * 0.2, y, 0.25), (s * 0.55, y - 0.05, 0.35), (s * 0.65, y - 0.2, 0.0)], 0.07)
            for t in (-0.3, 0, 0.3):
                segment(DARK, (s * 0.65, y - 0.2, 0.0), (s * (0.65 + 0.15 * math.cos(t)), y - 0.2 - 0.15 * math.sin(t + 1.2), 0.0), 0.025, 0.01)
    save("lizard")


def antlion():
    reset()
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=1.0, radius2=0.12, depth=0.45, location=(0, 0, 0.0), rotation=(math.pi, 0, 0))
    finish("d9b97a", True)
    bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.1, location=(0, 0, 0.22))
    finish("c9a463", True)
    ball("6b4f2a", (0, 0, -0.12), (0.2, 0.25, 0.12))
    for s in (-1, 1):
        segment("3a2a18", (s * 0.06, -0.2, -0.08), (s * 0.22, -0.5, 0.05), 0.035, 0.01)
    for i in range(14):
        a = i / 14 * math.tau
        ball("bfa06a", (math.cos(a) * 0.95, math.sin(a) * 0.95, 0.27), 0.05 + 0.03 * (i % 3), seg=8)
    save("antlion")


def sugar():
    reset()
    box("fbfbf8", (0, 0, 0.5), (0.5, 0.5, 0.5))
    for i in range(8):
        ball("ffffff", (random.uniform(-0.8, 0.8), random.uniform(-0.8, 0.8), 0.06), 0.07, seg=6)
    save("food_sugar")


def apple():
    reset()
    ball("d1322a", (0, 0, 0.5), (0.5, 0.5, 0.46), seg=20)
    ball("f6e7b0", (0.32, -0.12, 0.62), (0.22, 0.28, 0.24))
    tube("5a3a1a", (0, 0, 1.0), 0.03, 0.22, top=0.02)
    ball("4caf50", (0.1, 0, 1.05), (0.16, 0.06, 0.02), rot=(0, -0.4, 0))
    save("food_apple")


def seeds():
    reset()
    for i in range(9):
        a = i * 2.4
        r = 0.15 + i * 0.05
        ball("c8a26a" if i % 2 else "a97c3f", (math.cos(a) * r, math.sin(a) * r, 0.12 + (0.12 if i < 3 else 0)), (0.12, 0.2, 0.1), rot=(0, 0, a), seg=10)
    save("food_seeds")


def cricket():
    reset()
    ball("6b4a2b", (0, 0.3, 0.2), (0.22, 0.48, 0.18))
    ball("4a321c", (0, -0.25, 0.22), (0.2, 0.2, 0.17))
    ball("3a2614", (0, -0.5, 0.22), (0.15, 0.14, 0.14))
    for s in (-1, 1):
        segment("2a1a0c", (s * 0.05, -0.6, 0.28), (s * 0.4, -1.4, 0.35), 0.015, 0.006)
        limb("4a321c", [(s * 0.1, 0.25, 0.25), (s * 0.4, 0.55, 0.62), (s * 0.5, 0.95, 0.05)], 0.05)
        limb("4a321c", [(s * 0.12, -0.2, 0.2), (s * 0.35, -0.35, 0.3), (s * 0.45, -0.45, 0.0)], 0.03)
    save("food_cricket")


def leaf():
    reset()
    ball("3f9e3a", (0, 0, 0.06), (0.42, 0.8, 0.04), seg=20)
    tube("2b6e26", (0, 0, 0.1), 0.02, 1.7, rot=(math.pi / 2, 0, 0), verts=6)
    for i in range(4):
        y = -0.5 + i * 0.3
        for s in (-1, 1):
            segment("2b6e26", (0, y, 0.1), (s * 0.3, y - 0.2, 0.09), 0.012, 0.006)
    save("food_leaf")


def berries():
    reset()
    for i in range(7):
        a = i * 1.1
        r = 0.0 if i == 0 else 0.3
        ball("5b2a86" if i % 2 else "7d3cb5", (math.cos(a) * r, math.sin(a) * r, 0.25 + (0.25 if i == 0 else 0)), 0.24, seg=14)
    tube("3a5a1a", (0, 0, 0.75), 0.03, 0.3, top=0.02)
    save("food_berries")


def grass():
    reset()
    for i in range(14):
        a = i * 2.39
        r = 0.08 + (i % 4) * 0.08
        h = 0.6 + (i % 5) * 0.12
        tube("58a83a" if i % 3 else "7cc24a", (math.cos(a) * r, math.sin(a) * r, h / 2), 0.05, h, rot=(math.cos(a) * 0.3, math.sin(a) * 0.3, 0), top=0.0, verts=4, smooth=False)
    save("plant_grass")


def flower():
    reset()
    tube("3f8a2e", (0, 0, 0.5), 0.03, 1.0)
    ball("4caf50", (0.15, 0, 0.35), (0.16, 0.06, 0.03), rot=(0, -0.5, 0))
    for i in range(7):
        a = i / 7 * math.tau
        ball("ff5f8a", (math.cos(a) * 0.17, math.sin(a) * 0.17, 1.02), (0.13, 0.07, 0.03), rot=(0, 0, a), seg=10)
    ball("ffc928", (0, 0, 1.05), 0.09, seg=10)
    save("plant_flower")


def tree():
    reset()
    tube("6b4423", (0, 0, 0.7), 0.16, 1.4, top=0.09)
    for i, (x, y, z, s) in enumerate(((0, 0, 1.6, 0.65), (0.35, 0.1, 1.35, 0.45), (-0.3, -0.15, 1.4, 0.48), (0.05, 0.3, 1.95, 0.42), (-0.1, -0.25, 1.9, 0.4))):
        rock("3f8f3a" if i % 2 else "4fa444", (x, y, z), s, i)
    save("plant_tree")


def pine():
    reset()
    tube("5a3a1e", (0, 0, 0.3), 0.1, 0.6)
    for i in range(4):
        tube("2f6e3a" if i % 2 else "3a8048", (0, 0, 0.6 + i * 0.38), 0.6 - i * 0.12, 0.7, top=0.0, verts=10, smooth=False)
    save("plant_pine")


def bush():
    reset()
    for i in range(6):
        a = i * 1.7
        rock("4e9a3e" if i % 2 else "5cae48", (math.cos(a) * 0.3, math.sin(a) * 0.3, 0.3 + (i % 2) * 0.15), 0.35, i + 10)
    for i in range(5):
        a = i * 1.3
        ball("e03a3a", (math.cos(a) * 0.5, math.sin(a) * 0.5, 0.5), 0.05, seg=8)
    save("plant_bush")


def cactus():
    reset()
    tube("3e8a4e", (0, 0, 0.7), 0.2, 1.4, verts=12)
    ball("3e8a4e", (0, 0, 1.4), 0.2)
    for s, h in ((-1, 0.6), (1, 0.85)):
        tube("3e8a4e", (s * 0.3, 0, h), 0.11, 0.2, rot=(0, math.pi / 2, 0), verts=10)
        tube("3e8a4e", (s * 0.4, 0, h + 0.25), 0.11, 0.5, verts=10)
        ball("3e8a4e", (s * 0.4, 0, h + 0.5), 0.11)
    ball("ff6fa8", (0, 0, 1.6), (0.1, 0.1, 0.06), seg=10)
    save("plant_cactus")


def mushroom():
    reset()
    tube("f1e6d0", (0, 0, 0.3), 0.09, 0.6, top=0.07)
    ball("d6312a", (0, 0, 0.62), (0.38, 0.38, 0.2))
    for i in range(7):
        a = i * 0.9
        r = 0.12 + (i % 3) * 0.08
        ball("ffffff", (math.cos(a) * r, math.sin(a) * r, 0.76 - r * 0.25), 0.05, seg=8)
    save("plant_mushroom")


def fern():
    reset()
    for i in range(7):
        a = i / 7 * math.tau
        for k in range(5):
            d = 0.1 + k * 0.14
            ball("3b8d3b" if k % 2 else "4aa34a", (math.cos(a) * d, math.sin(a) * d, 0.15 + k * 0.08 - k * k * 0.02), (0.14 - k * 0.015, 0.06, 0.015), rot=(0, -0.3, a + math.pi / 2), seg=8)
    save("plant_fern")


def shrub():
    reset()
    for i in range(16):
        a = i * 2.2
        segment("9c7b4a", (0, 0, 0), (math.cos(a) * 0.45, math.sin(a) * 0.45, 0.4 + (i % 3) * 0.15), 0.025, 0.01)
    save("plant_shrub")


def stone():
    reset()
    rock("8a8580", (0, 0, 0.3), (0.6, 0.45, 0.35), 3)
    rock("9a958f", (0.45, 0.2, 0.15), (0.25, 0.22, 0.18), 4)
    save("plant_rock")


os.makedirs(OUT, exist_ok=True)
for fn in (ant, queen, spider, beetle, lizard, antlion, sugar, apple, seeds, cricket, leaf, berries, grass, flower, tree, pine, bush, cactus, mushroom, fern, shrub, stone):
    fn()
