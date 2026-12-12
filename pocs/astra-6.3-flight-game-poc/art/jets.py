import bpy
import bmesh
import math
from mathutils import Vector
from pathlib import Path

root = Path(__file__).resolve().parents[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
materials = {}

def paint(name, color, metal=.3, rough=.43):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = rough
    materials[name] = mat

paint("Airframe", (.34,.39,.45))
paint("Panel", (.22,.24,.27))
paint("Edge", (.45,.49,.53))
paint("Radome", (.18,.21,.25))
paint("Graphite", (.043,.055,.074))
paint("Glass", (.085,.054,.025), .75, .1)
paint("Rubber", (.009,.012,.017), .02, .75)
paint("Alloy", (.27,.28,.3), .8, .24)
paint("Inside", (.002,.003,.005), 0)
paint("White", (.78,.8,.81))
paint("Marker", (.93,.16,.018))

def mesh(name, vertices, faces, mat, smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    bm = bmesh.new()
    bm.from_mesh(data)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(data)
    bm.free()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(materials[mat])
    for poly in data.polygons:
        poly.use_smooth = smooth and len(poly.vertices)==4
    return obj

def tube(name, rings, mat, smooth=True):
    n = len(rings[0])
    faces = [list(range(n))]
    for i in range(len(rings)-1):
        for j in range(n):
            a,b = n*i+j,n*i+(j+1)%n
            faces.append([a,b,b+n,a+n])
    faces.append(list(range(n*(len(rings)-1), n*len(rings))))
    return mesh(name, sum(rings,[]), faces, mat, smooth)

def loft(rows, mat='Airframe', x=0, power=1, n=32):
    def shape(v):
        return math.copysign(abs(v)**power,v)
    circle = [(shape(math.cos(i*math.tau/n)),shape(math.sin(i*math.tau/n))) for i in range(n)]
    return tube(mat, [[(x+a*w, y, z+b*h) for a,b in circle] for y,w,z,h in rows], mat)

def rod(start, end, radius, mat, n=16):
    a,b = Vector(start),Vector(end)
    axis = (b-a).normalized()
    u = axis.orthogonal().normalized()*radius
    v = axis.cross(u)
    ring = [u*math.cos(math.tau*i/n)+v*math.sin(math.tau*i/n) for i in range(n)]
    tube(mat, [[p+d for d in ring] for p in [a,b]],mat)

def slab(points, delta, mat='Airframe'):
    tube(mat, [points,[tuple(Vector(p)+Vector(delta)) for p in points]], mat, False)

def wing(points, z, thick, mat='Airframe'):
    slab([(s*x,y,z) for x,y in points],(0,0,-thick),mat)

def stripe(points, mat='Panel', size=.012):
    for a,b in zip(points, points[1:]):
        rod(a,b,size,mat,6)

def wheel(x, y, r):
    side = 1 if x>=0 else -1
    hub = (x,y,r)
    top = (x*.76,y-.24,1.97)
    rod(hub,top,.073,'White')
    rod(hub,(x*.88,y-.12,1.12),.078,'Alloy')
    rod((x*.95,y-.05,.67),(x*.44,y+.71,1.71),.048,'Alloy')
    rod((x*.86,y-.14,1.04),(x*.66,y-.74,1.65),.044,'White')
    for i in [-1,1]:
        rod((x+i*.115,y,r),(x+i*.07,y-.12,r*2+.19),.042,'White')
    bpy.ops.mesh.primitive_torus_add(major_radius=r*.715,minor_radius=r*.285,major_segments=40,minor_segments=16,location=hub,rotation=(0,math.pi/2,0))
    tire = bpy.context.object
    tire.data.materials.append(materials['Rubber'])
    for p in tire.data.polygons:
        p.use_smooth=True
    for width,rad,mat in [(.109,.56,'Graphite'),(.115,.46,'White'),(.121,.32,'Alloy'),(.126,.145,'Edge')]:
        rod((x-width,y,r),(x+width,y,r),rad*r,mat,32)
    a = x+side*.22
    slab([(a,y+.46,1.7),(a,y-.63,1.7),(a+side*.15,y-.53,.85),(a+side*.15,y+.28,.99)],(.045,0,0),'Edge')

def airframe(model):
    stealth = model == 'f22'
    single = model == 'f16'
    p = .68 if stealth else .94
    loft([(9.5,.018,2.08,.02),(8.8,.32,2.15,.24),(8,.53,2.21,.42),(7.1,.708,2.27,.57)],'Radome',power=p)
    loft([(7.1,.71,2.27,.57),(6,.825,2.34,.72),(4.8,.91,2.39,.84),(3.4,.99,2.41,.91),(1.3,1.13,2.39,.87),(-2,1.19,2.33,.8),(-5,1.02,2.29,.62),(-7.6,.8,2.27,.39)],power=p)
    loft([(6.96,.725,2.28,.595),(7.01,.724,2.28,.59)],'Panel',power=p)
    loft([(6.58,.24,2.93,.033),(5.28,.66,3,.34),(3.12,.75,3.09,.36),(1,.73,3.09,.3),(-4,.46,2.9,.1)],'Panel')
    canopy = [(6.39,.09,2.967,.04),(5.95,.406,3.06,.32),(5.28,.553,3.12,.588),(4.71,.607,3.16,.691),(4.04,.622,3.2,.66),(3.4,.594,3.23,.522),(2.97,.544,3.22,.39),(2.51,.43,3.21,.12)]
    loft(canopy,'Glass')
    for index in [1,6] if not stealth else [6]:
        y,w,z,h = canopy[index]
        loft([(v,w+.022,z,h+.026) for v in [y-.04,y+.04]],'Graphite')
    if single:
        loft([(3,.81,1.57,.47),(2,.85,1.58,.52),(-3,1,2.06,.845),(-7.3,.87,2.26,.85)],power=.84)
        loft([(3.02,.73,1.57,.402),(3.05,.72,1.57,.4)],'Inside',power=.84)
    global s
    for s in [-1,1]:
        stripe([(s*w,y,z+.022) for y,w,z,h in canopy],'Graphite',.044)
        if not single:
            x = s*1.27
            loft([(3.3,.804,2.126,.694),(1.2,.94,2.25,.814),(-3,.98,2.325,.905),(-5,.947,2.29,.89),(-7.35,.81,2.24,.72)],x=x,power=.4 if stealth else .65)
            def mouth(y,w,h):
                return [(s*(1.27+a*w), y+.24*b-.24*a, 2.13+b*h) for a,b in [(-.76,1),(1,1),(.73,-1),(-1,-1)]]
            tube('rim',[mouth(3.26,.8,.695),mouth(3.85,.83,.716)],'Edge',False)
            tube('duct',[mouth(3.86,.751,.644),mouth(3.89,.746,.64)],'Inside',False)
            wing([(.47,6.65),(2.28,3.79),(2.77,1.32),(1,-3)],2.83,.13)
            stripe([(s*2.193,1,2.04),(s*2.216,-2,2.04),(s*2.16,-4,2.04)],'Panel',.024)
        else:
            wing([(.62,6.27),(1.78,1.58),(1.92,-3),(.88,-6)],2.45,.15)
        tip = 5.96 if single else 6.81
        leading = 3 if stealth else 2.12
        end = -2.07 if stealth else -2.72
        h = 2.72 if not single else 2.42
        wing([(1,leading+.82),(2,leading),(tip,end),(tip,end-1.43),(3.43,-5.74),(1,-5.42)],h,.128)
        wing([(2,leading),(tip,end),(tip,end-.138),(2,leading-.37)],h+.014,.165,'Edge')
        wing([(tip,end-1.15),(tip,end-1.43),(3.43,-5.74),(2,-5.5),(2,-4.76),(3.42,-5.04)],h+.018,.154,'Panel')
        wing([(tip-.23,end+.11),(tip,end),(tip,end-1.41),(tip-.23,end-1.55)],h+.03,.18,'Graphite')
        wing([(tip-.235,end-.15),(tip+.005,end-.32),(tip+.005,end-.52),(tip-.235,end-.38)],h+.04,.2,'Marker')
        for t in [.28,.67]:
            x = 2+t*(tip-2)
            stripe([(s*x,leading+(end-leading)*t,h+.017),(s*x,-5.59+2.03*t,h+.017)],'Panel')
        wing([(1,-4.9),(2.45,-4.4),(4.43,-7.13),(4.32,-8.69),(3.19,-9.12),(.96,-8.22)],2.288,.137)
        wing([(1,-7.74),(4.36,-8.12),(4.32,-8.69),(3.19,-9.12),(1,-8.22)],2.3,.16,'Panel')
        for y in [-4.8,-3.6,-2.4]:
            wing([(2.8,y),(3.15,y-.05),(3.15,y-.15),(2.8,y-.1)],h+.031,.047,'Edge')
        for j in range(7):
            wing([(3.26,-1.04-j*.105),(3.72,-1.36-j*.105),(3.72,-1.405-j*.105),(3.26,-1.085-j*.105)],h+.02,.035,'Panel')
        if s==-1:
            wing([(4.48,-2.4),(6.14,-2.4),(6.14,-2.76),(4.48,-2.76)],h+.037,.04,'Graphite')
            for n in (4.52,5.7):
                wing([(n,-2.495),(n+.39,-2.495),(n+.39,-2.665),(n,-2.665)],h+.046,.045,'Edge')
            for radius,material,dz in [(.481,'Graphite',.04),(.373,'Edge',.053)]:
                ring = []
                for j in range(20):
                    a = j*math.tau/20
                    r = radius*(.43 if j%4==2 and dz>.05 else 1)
                    if dz>.05 and j%2: continue
                    ring.append((5.31+math.sin(a)*r,-2.58+math.cos(a)*r))
                wing(ring,h+dz,.046,material)
        for y,w,z,r in [(6,.825,2.34,.72),(4.8,.91,2.39,.84)]:
            ring = []
            for j in range(-7,8):
                a = j*math.pi/16
                ring.append((s*(w+.005)*math.cos(a)**p,y,z+r*math.copysign(abs(math.sin(a))**p,a)))
            stripe(ring,'Panel',.009)
        if not single:
            for j in range(5):
                stripe([(s*2.19,2.27-j*.17,2.52),(s*2.2,2.11-j*.17,2.23)],'Graphite',.027)
        if single and s==-1:
            continue
        engine = 0 if single else s*1.27
        for y,back,width,mat in [(-7.28,-7.52,.79,'Graphite'),(-7.52,-7.62,.78,'Alloy'),(-7.62,-8.47,.76,'Graphite'),(-8.46,-8.5,.605,'Inside'),(-8.51,-8.53,.43,'Rubber')]:
            loft([(y,width,2.24,width*.915),(back,width*.917,2.24,width*.84)],mat,engine,.62 if stealth else 1,24)
        for i in range(24):
            a = i*math.tau/24
            rod((engine+.761*math.cos(a),-7.64,2.24+.7*math.sin(a)),(engine+.695*math.cos(a),-8.44,2.24+.64*math.sin(a)),.026,'Alloy')
        base = 0 if single else 1.79
        cant = .383 if stealth else 0
        def fin(points, offset, mat='Airframe'):
            slab([(s*(base+(z-2.48)*cant+offset),y,z) for y,z in points],(s*.09,0,0),mat)
        fin([(-2.26,2.49),(-5.14,5.72),(-7.17,5.72),(-7.55,2.55)],-.045)
        fin([(-5.14,5.72),(-7.17,5.72),(-7.21,5.38),(-4.84,5.38)],-.04,'Graphite')
        fin([(-4.84,5.38),(-7.21,5.38),(-7.22,5.27),(-4.75,5.27)],-.032,'Marker')
        fin([(-6.46,5.2),(-7.22,5.2),(-7.46,3.13),(-6.59,3.13)],-.036,'Panel')
        def inside_fin(points,mat):
            slab([(s*(base+(z-2.48)*cant-.055),y,z) for y,z in points],(s*.014,0,0),mat)
        inside_fin([(-5.14,5.72),(-7.17,5.72),(-7.21,5.38),(-4.84,5.38)],'Graphite')
        inside_fin([(-4.84,5.38),(-7.21,5.38),(-7.22,5.27),(-4.75,5.27)],'Marker')
        inside_fin([(-6.46,5.2),(-7.22,5.2),(-7.46,3.13),(-6.59,3.13)],'Panel')
        for label,y,z,size in [('AF',-5.56,4.44,.93),('08  143',-5.56,3.86,.305)]:
            bpy.ops.object.text_add(location=(s*(base+(z-2.48)*cant+.062),y,z))
            obj = bpy.context.object
            obj.data.body = label
            obj.data.size = size
            obj.data.align_x = 'CENTER'
            obj.data.align_y = 'CENTER'
            obj.rotation_euler = (math.pi/2+math.atan(cant),0,s*math.pi/2)
            obj.data.materials.append(materials['Graphite'])
            bpy.ops.object.convert(target='MESH')

def combine(name):
    bpy.ops.object.select_all(action='SELECT')
    bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    obj.name = name
    bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    return obj

for model in ['f22','f16','f15']:
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    airframe(model)
    body = combine('Hull')
    body.hide_set(True)
    wheel(0,5.17,.318)
    for side in [-1,1]:
        wheel(side*(1.38 if model=='f16' else 1.933),-1.96,.46)
    combine('Gear')
    body.hide_set(False)
    bpy.ops.export_scene.gltf(filepath=str(root/'public'/f'{model}.glb'),export_format='GLB',export_yup=True)
