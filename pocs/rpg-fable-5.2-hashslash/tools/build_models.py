import bpy
import sys
import os
import math

OUT = sys.argv[sys.argv.index("--") + 1]
MATS = {}
HALF = math.pi / 2

SKIN = "ffd9b3"
HAIR = "2b2233"
KIMONO = "4a8fe7"
RED = "e8413c"
GOLD = "f2c230"
DARK = "1d1a26"
WHITE = "ffffff"
PINK = "ff9aa8"
LEAF = "3fa34d"


def lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def mat(code, glow=0.0):
    key = (code, glow)
    if key in MATS:
        return MATS[key]
    m = bpy.data.materials.new("m_" + code)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    rgb = [lin(int(code[i:i + 2], 16) / 255) for i in (0, 2, 4)]
    bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1)
    bsdf.inputs["Roughness"].default_value = 0.9
    if glow:
        bsdf.inputs["Emission Color"].default_value = (rgb[0], rgb[1], rgb[2], 1)
        bsdf.inputs["Emission Strength"].default_value = glow
    MATS[key] = m
    return m


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MATS.clear()


def save(name):
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, name + ".glb"), export_format="GLB")
    print("exported", name)


def pivot(name, loc=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    o.parent = parent
    return o


def done(name, code, parent, smooth, glow):
    o = bpy.context.active_object
    o.name = name
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    for p in o.data.polygons:
        p.use_smooth = smooth and len(p.vertices) <= 4
    o.data.materials.append(mat(code, glow))
    o.parent = parent
    return o


def three(v):
    return (v, v, v) if isinstance(v, (int, float)) else v


def ball(name, code, loc, scale, parent, rot=(0, 0, 0), glow=0.0):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=1, location=loc, rotation=rot, scale=three(scale))
    return done(name, code, parent, True, glow)


def tube(name, code, loc, radius, depth, parent, rot=(0, 0, 0), top=None, scale=(1, 1, 1), glow=0.0):
    bpy.ops.mesh.primitive_cone_add(vertices=18, radius1=radius, radius2=radius if top is None else top, depth=depth, location=loc, rotation=rot, scale=scale)
    return done(name, code, parent, True, glow)


def box(name, code, loc, half, parent, rot=(0, 0, 0), glow=0.0):
    bpy.ops.mesh.primitive_cube_add(size=2, location=loc, rotation=rot, scale=half)
    return done(name, code, parent, False, glow)


def gem(name, code, loc, scale, parent, rot=(0, 0, 0), glow=0.0):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1, location=loc, rotation=rot, scale=three(scale))
    return done(name, code, parent, False, glow)


def front(center, radii, x, z, push=0.0):
    r = three(radii)
    dx = (x - center[0]) / r[0]
    dz = (z - center[2]) / r[2]
    return (x, center[1] - r[1] * math.sqrt(max(1 - dx * dx - dz * dz, 0)) - push, z)


def face(parent, center, radii, spread, z, size, cheeks=True, angry=False, mouth=True):
    for s in (-1, 1):
        ball("eye", DARK, front(center, radii, s * spread, z), (size * 0.7, size * 0.35, size), parent)
        ball("shine", WHITE, front(center, radii, s * spread - size * 0.2, z + size * 0.4, size * 0.3), size * 0.28, parent)
        if cheeks:
            ball("cheek", PINK, front(center, radii, s * spread * 1.7, z - size * 1.3), (size * 0.8, size * 0.2, size * 0.45), parent)
        if angry:
            box("brow", DARK, front(center, radii, s * spread, z + size * 1.25, 0.01), (size * 1.0, 0.02, size * 0.22), parent, rot=(0, -0.45 * s, 0))
    if mouth:
        ball("mouth", "c2475a", front(center, radii, 0, z - size * 1.4), (size * 0.45, size * 0.2, size * 0.3), parent)


def hero():
    reset()
    root = pivot("hero")
    for s, n in ((1, "L"), (-1, "R")):
        leg = pivot("leg" + n, (s * 0.15, 0, 0.34), root)
        ball("pants", "3a3a5c", (0, 0, -0.14), (0.13, 0.15, 0.2), leg)
        ball("foot", "8a5a3c", (0, -0.05, -0.28), (0.13, 0.19, 0.07), leg)
    body = pivot("body", (0, 0, 0.32), root)
    ball("kimono", KIMONO, (0, 0, 0.3), (0.34, 0.3, 0.36), body)
    tube("belt", HAIR, (0, 0, 0.2), 0.34, 0.1, body, scale=(1, 0.9, 1))
    pads = pivot("pads", (0, 0, 0), body)
    for s in (-1, 1):
        ball("pad", GOLD, (s * 0.36, 0, 0.54), (0.17, 0.2, 0.1), pads)
        ball("padrim", RED, (s * 0.4, 0, 0.5), (0.17, 0.21, 0.06), pads)
    for s, n in ((1, "L"), (-1, "R")):
        arm = pivot("arm" + n, (s * 0.37, 0, 0.5), body)
        ball("sleeve", KIMONO, (0, 0, -0.13), (0.1, 0.11, 0.19), arm)
        ball("hand", SKIN, (0, 0, -0.33), 0.085, arm)
        if n == "R":
            pivot("grip", (0, 0, -0.33), arm)
    head = pivot("head", (0, 0, 0.6), body)
    c = (0, 0, 0.42)
    r = 0.46
    ball("skull", SKIN, c, r, head)
    ball("hair", HAIR, (0, 0.07, 0.5), (0.48, 0.47, 0.43), head)
    for x in (-0.2, 0, 0.2):
        ball("bang", HAIR, front(c, r, x, 0.72 - abs(x) * 0.2), (0.13, 0.05, 0.1), head)
    ball("knot", HAIR, (0, 0.1, 1.0), 0.13, head)
    tube("tie", RED, (0, 0.1, 0.89), 0.07, 0.06, head)
    tube("band", RED, (0, 0.05, 0.63), 0.475, 0.08, head)
    for s in (-1, 1):
        ball("tail", RED, (s * 0.08, 0.55, 0.5), (0.05, 0.03, 0.16), head, rot=(-0.4, 0, s * 0.3))
    face(head, c, r, 0.17, 0.4, 0.095)
    kabuto = pivot("kabuto", (0, 0, 0), head)
    ball("dome", "3b3f58", (0, 0.04, 0.66), (0.51, 0.5, 0.3), kabuto)
    tube("brim", GOLD, (0, 0.04, 0.64), 0.53, 0.05, kabuto)
    for s in (-1, 1):
        tube("crest", GOLD, (s * 0.16, -0.36, 0.98), 0.07, 0.42, kabuto, rot=(0, s * 0.5, 0), top=0, scale=(1, 0.4, 1))
    save("hero")


def sword(tier, blade, length, glow, guard, stick=False):
    reset()
    root = pivot("sword")
    tube("handle", HAIR, (0, 0, 0), 0.03, 0.24, root, rot=(HALF, 0, 0))
    ball("pommel", guard, (0, 0.13, 0), 0.045, root)
    if stick:
        tube("blade", blade, (0, -0.12 - length / 2, 0), 0.04, length, root, rot=(HALF, 0, 0))
        for i in (0.3, 0.6):
            tube("joint", "5fa83e", (0, -0.12 - length * i, 0), 0.047, 0.03, root, rot=(HALF, 0, 0))
    else:
        tube("guard", guard, (0, -0.13, 0), 0.1, 0.03, root, rot=(HALF, 0, 0))
        box("blade", blade, (0, -0.145 - length / 2, 0), (0.014, length / 2, 0.05), root, glow=glow)
        tube("tip", blade, (0, -0.145 - length - 0.07, 0), 0.05, 0.14, root, rot=(HALF, 0, 0), top=0, scale=(0.28, 1, 1), glow=glow)
    if tier == 4:
        gem("star", "fff6b0", (0, -0.13, 0.09), 0.07, root, glow=3)
    save("sword" + str(tier))


def slime():
    reset()
    root = pivot("slime")
    body = pivot("body", (0, 0, 0), root)
    c = (0, 0, 0.42)
    r = (0.6, 0.56, 0.44)
    ball("blob", "7ed957", c, r, body)
    ball("gloss", WHITE, front(c, r, -0.3, 0.68), (0.1, 0.04, 0.06), body)
    face(body, c, r, 0.2, 0.46, 0.09)
    tube("stem", LEAF, (0, 0, 0.9), 0.02, 0.14, body)
    ball("leaf", LEAF, (0.1, 0, 0.98), (0.13, 0.06, 0.03), body, rot=(0, -0.4, 0))
    save("slime")


def oni(name, skin, king):
    reset()
    root = pivot(name)
    shade = "b53a36" if not king else "6a44ad"
    for s, n in ((1, "L"), (-1, "R")):
        leg = pivot("leg" + n, (s * 0.2, 0, 0.3), root)
        ball("thigh", skin, (0, 0, -0.12), (0.14, 0.15, 0.2), leg)
        ball("foot", shade, (0, -0.05, -0.25), (0.15, 0.2, 0.08), leg)
    body = pivot("body", (0, 0, 0.28), root)
    ball("belly", skin, (0, 0, 0.34), (0.42, 0.36, 0.38), body)
    ball("pants", GOLD, (0, 0, 0.2), (0.43, 0.37, 0.24), body)
    for i in range(5):
        a = i * math.tau / 5
        box("stripe", DARK, (math.sin(a) * 0.4, math.cos(a) * 0.34, 0.2), (0.03, 0.05, 0.1), body, rot=(0, 0, -a))
    for s, n in ((1, "L"), (-1, "R")):
        arm = pivot("arm" + n, (s * 0.46, 0, 0.5), body)
        ball("upper", skin, (0, 0, -0.14), (0.11, 0.11, 0.2), arm)
        ball("fist", shade, (0, 0, -0.32), 0.1, arm)
        if n == "R":
            tube("club", "8a5a3c", (0, -0.3, -0.32), 0.05, 0.75, arm, rot=(HALF, 0, 0), top=0.15)
            for i in range(4):
                gem("stud", "d9d2c0", (0.12 * math.cos(i * HALF), -0.5, -0.32 + 0.12 * math.sin(i * HALF)), 0.05, arm)
    head = pivot("head", (0, 0, 0.62), body)
    c = (0, 0, 0.36)
    r = 0.44
    ball("skull", skin, c, r, head)
    ball("curls", HAIR, (0, 0.06, 0.7), (0.3, 0.3, 0.16), head)
    for s in (-1, 1):
        tube("horn", "fff1c1", (s * 0.22, 0, 0.84), 0.09, 0.3, head, rot=(0, s * 0.3, 0), top=0)
        tube("fang", WHITE, front(c, r, s * 0.1, 0.2, 0.01), 0.035, 0.1, head, top=0)
    face(head, c, r, 0.17, 0.4, 0.085, cheeks=False, angry=True, mouth=False)
    ball("mouth", DARK, front(c, r, 0, 0.17), (0.15, 0.03, 0.035), head)
    if king:
        tube("crown", GOLD, (0, 0, 0.86), 0.24, 0.12, head)
        for i in range(6):
            a = i * math.tau / 6
            tube("spike", GOLD, (math.sin(a) * 0.2, math.cos(a) * 0.2, 0.98), 0.06, 0.16, head, top=0)
        gem("jewel", RED, (0, -0.24, 0.86), 0.06, head, glow=1.5)
        ball("cape", "5a2a8a", (0, 0.22, 0.3), (0.44, 0.2, 0.42), body)
    save(name)


def crow():
    reset()
    root = pivot("crow")
    body = pivot("body", (0, 0, 0), root)
    c = (0, 0, 0.5)
    r = (0.42, 0.42, 0.46)
    ball("feathers", "3d4a7a", c, r, body)
    ball("belly", "c9d4f5", (0, -0.13, 0.4), (0.3, 0.31, 0.3), body)
    tube("beak", "f5a623", front(c, r, 0, 0.5, 0.08), 0.1, 0.26, body, rot=(HALF, 0, 0), top=0)
    for s in (-1, 1):
        ball("white", WHITE, front(c, r, s * 0.17, 0.66), (0.1, 0.04, 0.1), body)
        ball("pupil", DARK, front(c, r, s * 0.16, 0.65, 0.03), (0.05, 0.03, 0.05), body)
        box("brow", DARK, front(c, r, s * 0.17, 0.77, 0.03), (0.1, 0.02, 0.025), body, rot=(0, -0.5 * s, 0))
        ball("claw", "f5a623", (s * 0.15, -0.05, 0.03), (0.08, 0.12, 0.05), body)
    tube("cap", RED, (0, -0.05, 0.99), 0.13, 0.12, body, top=0.07)
    ball("tailfan", "2c3660", (0, 0.44, 0.42), (0.14, 0.22, 0.05), body, rot=(0.4, 0, 0))
    for s, n in ((1, "L"), (-1, "R")):
        wing = pivot("wing" + n, (s * 0.38, 0, 0.55), body)
        ball("wing", "2c3660", (s * 0.24, 0, 0), (0.28, 0.14, 0.05), wing)
    save("crow")


def feather():
    reset()
    root = pivot("feather")
    ball("vane", "2c3660", (0, 0, 0), (0.09, 0.32, 0.03), root, glow=0.6)
    ball("vanetip", "c9d4f5", (0, -0.24, 0), (0.06, 0.1, 0.035), root, glow=1)
    save("feather")


def chest():
    reset()
    root = pivot("chest")
    box("base", "b5533c", (0, 0, 0.28), (0.55, 0.38, 0.28), root)
    for s in (-1, 1):
        box("trim", GOLD, (s * 0.4, 0, 0.28), (0.06, 0.39, 0.29), root)
    ball("treasure", "ffe45c", (0, 0, 0.54), (0.45, 0.3, 0.1), root, glow=2)
    lid = pivot("lid", (0, 0.38, 0.56), root)
    tube("top", "c9603f", (0, -0.38, 0), 0.38, 1.1, lid, rot=(0, HALF, 0), scale=(0.7, 1, 1))
    for s in (-1, 1):
        tube("toptrim", GOLD, (s * 0.4, -0.38, 0), 0.39, 0.12, lid, rot=(0, HALF, 0), scale=(0.7, 1, 1))
    box("lock", GOLD, (0, -0.77, -0.02), (0.09, 0.03, 0.11), lid)
    save("chest")


def sakura():
    reset()
    root = pivot("sakura")
    tube("trunk", "7a4a35", (0, 0, 0.9), 0.22, 1.8, root, top=0.13)
    puffs = (((0, 0, 2.4), 1.0, "ffb7d5"), ((0.7, 0.2, 2.0), 0.7, "ff9cc4"), ((-0.7, -0.1, 2.1), 0.75, "ffc9e0"),
             ((0.1, -0.6, 2.0), 0.6, "ffc9e0"), ((0, 0.6, 2.2), 0.65, "ff9cc4"), ((0.2, 0, 3.1), 0.6, "ffc9e0"))
    for loc, size, code in puffs:
        ball("blossom", code, loc, size, root)
    save("sakura")


def pine():
    reset()
    root = pivot("pine")
    tube("trunk", "7a4a35", (0, 0, 0.4), 0.16, 0.8, root)
    for i, code in enumerate(("3f9b5a", "4fb06a", "63c47c")):
        tube("layer", code, (0, 0, 1.2 + i * 0.75), 1.0 - i * 0.25, 1.2, root, top=0)
    save("pine")


def rock():
    reset()
    root = pivot("rock")
    gem("big", "9aa0b5", (0, 0, 0.3), (0.7, 0.6, 0.45), root, rot=(0.2, 0.1, 0.4))
    gem("small", "b4b9cc", (0.55, 0.2, 0.15), (0.3, 0.3, 0.22), root, rot=(0.5, 0.3, 0.1))
    ball("moss", "8fd66b", (-0.1, 0, 0.66), (0.35, 0.3, 0.08), root)
    save("rock")


def lantern():
    reset()
    root = pivot("lantern")
    tube("foot", "9aa0b5", (0, 0, 0.08), 0.3, 0.16, root)
    tube("post", "b4b9cc", (0, 0, 0.55), 0.11, 0.8, root)
    tube("tray", "9aa0b5", (0, 0, 0.98), 0.3, 0.08, root)
    box("house", "b4b9cc", (0, 0, 1.2), (0.2, 0.2, 0.18), root)
    ball("light", "ffe08a", (0, 0, 1.2), (0.23, 0.23, 0.12), root, glow=3)
    tube("roof", "7d8299", (0, 0, 1.52), 0.42, 0.3, root, top=0.05)
    ball("cap", "9aa0b5", (0, 0, 1.7), 0.07, root)
    save("lantern")


def torii():
    reset()
    root = pivot("torii")
    for s in (-1, 1):
        tube("post", RED, (s * 1.4, 0, 1.6), 0.16, 3.2, root)
        tube("shoe", HAIR, (s * 1.4, 0, 0.15), 0.2, 0.3, root)
    box("lintel", HAIR, (0, 0, 3.32), (2.0, 0.17, 0.1), root)
    box("beam", RED, (0, 0, 3.12), (1.8, 0.14, 0.1), root)
    box("tie", RED, (0, 0, 2.5), (1.5, 0.08, 0.09), root)
    box("plate", GOLD, (0, 0, 2.82), (0.16, 0.06, 0.2), root)
    save("torii")


def bamboo():
    reset()
    root = pivot("bamboo")
    stalks = ((0, 0, 3.2, 0.03), (0.28, 0.1, 2.6, -0.06), (-0.22, 0.2, 2.9, 0.07), (0.05, -0.26, 2.3, -0.04))
    for x, y, h, lean in stalks:
        tube("stalk", "8fce5a", (x, y, h / 2), 0.07, h, root, rot=(lean, lean, 0))
        for k in (0.35, 0.65):
            tube("joint", "5fa83e", (x, y, h * k), 0.08, 0.04, root, rot=(lean, lean, 0))
        for s in (-1, 1):
            ball("leaf", LEAF, (x + s * 0.22, y, h - 0.15), (0.24, 0.07, 0.03), root, rot=(0, s * 0.5, 0))
    save("bamboo")


def flower(index, petal):
    reset()
    root = pivot("flower")
    tube("stem", LEAF, (0, 0, 0.14), 0.02, 0.28, root)
    for i in range(5):
        a = i * math.tau / 5
        ball("petal", petal, (math.sin(a) * 0.09, math.cos(a) * 0.09, 0.3), (0.07, 0.07, 0.03), root)
    ball("heart", "ffe45c", (0, 0, 0.32), 0.05, root)
    save("flower" + str(index))


def grass():
    reset()
    root = pivot("grass")
    for x, y, h, lean in ((0, 0, 0.4, 0), (0.1, 0.04, 0.3, 0.3), (-0.1, -0.03, 0.32, -0.3)):
        tube("blade", "6fc45a", (x, y, h / 2), 0.05, h, root, rot=(0, lean, 0), top=0)
    save("grass")


def heart():
    reset()
    root = pivot("heart")
    for s in (-1, 1):
        ball("lobe", "ff5a7a", (s * 0.11, 0, 0.08), (0.15, 0.1, 0.15), root, glow=0.5)
    tube("point", "ff5a7a", (0, 0, -0.08), 0.21, 0.26, root, rot=(math.pi, 0, 0), top=0, scale=(1, 0.48, 1), glow=0.5)
    save("heart")


os.makedirs(OUT, exist_ok=True)
hero()
sword(0, "8fce5a", 0.8, 0, GOLD, stick=True)
sword(1, "cfd6e4", 0.9, 0, GOLD)
sword(2, "5fe0b0", 1.0, 0.4, "2f8f6f")
sword(3, "ff7a3c", 1.1, 1.5, RED)
sword(4, "ffe45c", 1.25, 2.5, "ffffff")
slime()
oni("oni", "e8544a", False)
oni("king", "8a5cd6", True)
crow()
feather()
chest()
sakura()
pine()
rock()
lantern()
torii()
bamboo()
flower(0, "ff9cc4")
flower(1, "ffffff")
flower(2, "ffd24a")
grass()
heart()
