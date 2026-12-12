import * as T from 'three'
import { clamp,local } from './sim.js'

function hash(x,z) {
  const n = Math.sin(x*237.9+z*459.31)*43758.5453
  return n-Math.floor(n)
}
const smooth = x => x*x*(3-2*x)
function noise(x,z) {
  const u = Math.floor(x), v = Math.floor(z)
  const a = smooth(x-u), b = smooth(z-v)
  return (1-b)*((1-a)*hash(u,v)+a*hash(u+1,v))+b*((1-a)*hash(u,v+1)+a*hash(u+1,v+1))
}

let heights
export async function loadTerrain() {
  const response = await fetch('./tahoe.bin')
  heights = new Int16Array(await response.arrayBuffer())
  if(heights.length!==768*768) throw new Error('Missing elevation data')
}

function sample(x,z) {
  const u = 347+x/38, v = 376+z/38
  const i = Math.floor(u), j = Math.floor(v)
  const index = j*768+i
  const a = u-i, b = v-j
  return (1-b)*((1-a)*heights[index]+a*heights[index+1])+b*((1-a)*heights[index+768]+a*heights[index+769])
}

export function elevation(x,z) {
  const u = local(x), v = local(z)
  const flat = Math.max(Math.abs(u)-960,Math.abs(v)-2450)
  if(flat<=0) return 0
  const edge = smooth(clamp((Math.max(Math.abs(u),Math.abs(v))-9700)/2300,0,1))
  const h = (sample(u,v)-1907)*1.55
  const border = 350+noise(x/1800,z/1800)*700+noise(x/500,z/500)*290
  return (h*(1-edge)+border*edge)*smooth(clamp(flat/370,0,1))
}

function grass() {
  const size = 512
  const data = new Uint8Array(size*size*4)
  for(let i=0;i<size*size;i++) {
    const x = i%size, z = Math.floor(i/size)
    const a = Math.min(255,95+Math.random()*74+noise(x/4,z/4)*65+noise(x/15,z/15)*72)
    data.set([a,a,a,255],i*4)
  }
  const texture = new T.DataTexture(data,size,size)
  texture.wrapS = texture.wrapT = T.RepeatWrapping
  texture.magFilter = T.LinearFilter
  texture.minFilter = T.LinearMipmapLinearFilter
  texture.generateMipmaps = true
  texture.needsUpdate = true
  return texture
}

const forest = new T.Color('#314c36')
const rock = new T.Color('#897e74')
const snow = new T.Color('#f5faff')

function terrainTile(cx,cz,material) {
  const width = 2000
  const geometry = new T.PlaneGeometry(width,width,48,48).rotateX(-Math.PI/2)
  const {position,uv} = geometry.attributes
  const colors = []
  const color = new T.Color()
  for(let i=0;i<position.count;i++) {
    const x = position.getX(i)+cx, z = position.getZ(i)+cz
    const h = elevation(x,z)
    position.setY(i,h-.12)
    uv.setXY(i,x/280,z/280)
    const moisture = noise(x/480,z/480)*.7+noise(x/110,z/110)*.3
    const mix = (min,max) => smooth(clamp((h-min)/(max-min),0,1))
    color.set('#b3a367').lerp(forest,smooth(clamp((moisture-.23)*1.65,0,1)))
    color.lerp(forest,mix(0,145)*.78)
    color.lerp(rock,mix(275+moisture*280,720+moisture*320))
    color.lerp(snow,mix(780+moisture*430,970+moisture*410))
    color.multiplyScalar(.68+moisture*.56+hash(x,z)*.31)
    colors.push(color.r,color.g,color.b)
  }
  geometry.setAttribute('color',new T.Float32BufferAttribute(colors,3))
  geometry.computeVertexNormals()
  const mesh = new T.Mesh(geometry,material)
  mesh.position.set(cx,0,cz)
  return mesh
}

function batch(parent,geometry,items) {
  const mesh = new T.InstancedMesh(geometry,new T.MeshLambertMaterial(),items.length)
  const dummy = new T.Object3D()
  items.forEach(([x,y,z,w,h,d,color,angle=0],i) => {
    dummy.position.set(x,y,z)
    dummy.scale.set(w,h,d)
    dummy.rotation.y = angle
    dummy.updateMatrix()
    mesh.setMatrixAt(i,dummy.matrix)
    mesh.setColorAt(i,new T.Color(color))
  })
  parent.add(mesh)
  return mesh
}

function village(scene) {
  const town = new T.Group()
  const blocks = [], trees = [], roofs = [], shadows = []
  const box = (...args) => blocks.push(args)
  const line = (x,z,w,d,color='#f4f2e2') => box(x,.105,z,w,.022,d,color)
  box(0,-.14,0,90,.32,2900,'#4b5157')
  for(let z=-1400;z<=1400;z+=64) line(0,z,1.5,33)
  for(const s of [-1,1]) {
    line(s*42,0,1,2890)
    for(let z=-1400;z<1450;z+=50) box(s*46,.49,z,.65,1,.65,'#fcbd36')
    for(let i=1;i<=6;i++) line(i*12-42,s*1390,7,42)
    for(let i=0;i<4;i++) line(s*22,1150-740*i,6,48)
  }
  box(-194,-.1,0,265,.24,1400,'#a39e92')
  for(let z=-550;z<=550;z+=180) {
    box(-264,10,z,88,20,116,'#b2b4b2')
    box(-264,20,z,93,2,123,'#dbdcd4')
    box(-219,8,z,2,16,96,'#373f47')
    for(let i=-4;i<=4;i++) box(-217.8,8,z+i*10,.5,16,.6,'#a4a8aa')
    box(-217,13,z,1,2.3,94,'#657a85')
    box(-217,18,z,1,2,99,'#dc7033')
    line(-131,z,144,1.2,'#edb939')
  }
  box(-163,27,710,19,54,19,'#dedccf')
  box(-163,54,710,32,9,32,'#284254')
  box(-163,60,710,35,3,35,'#faf6ec')
  box(-163,69,710,1,17,1,'#d66a49')
  for(let x=185;x<=905;x+=180) {
    box(x,0,0,17,.14,4780,'#525457')
    for(let z=-2340;z<2390;z+=42) line(x,z,.5,15,'#ffdb86')
  }
  for(let i=-10;i<=10;i++) {
    box(547,.005,i*220,736,.12,17,'#525457')
    if(i===10) break
    for(let j=0;j<12;j++) {
      const x = 215+j*60, z = i*220+42+hash(i+33,j)*24
      const h = 5+hash(i,j)*11+110*Math.exp(-((i+3)**2+(j-7)**2)/10)
      for(const r of [0,104]) {
        if(hash(i+r,j-20)<.18) continue
        const wide = 14+hash(j,i)*24
        const depth = 19+hash(i,j+12)*28
        const base = h*(r ? .68 : 1)
        box(x,base/2,z+r,wide,base,depth,base>24 ? '#435e6e' : '#bfb197')
        shadows.push([x+base*.37,.041,z+r+base*.25,wide+base*.72,.01,depth+base*.45,'#343b33'])
        if(base<21) roofs.push([x,base+3,z+r,wide*.77,6,depth*.78,hash(j,i)>.65 ? '#914e34' : '#74746f',Math.PI/4])
        else box(x,base+1,z+r,wide+1,2,depth+1,'#bdc3bf')
        if(base>24) for(let k=5;k<base;k+=6) box(x,k,z+r,wide+1,1,depth+1,'#a9b2b8')
      }
      trees.push([x+24,6,z+53,6,16,6,'#425f2a'])
    }
  }
  for(let i=0;i<1250;i++) {
    const x = hash(i,16)*1840-920, z = hash(i,21)*4590-2295
    if((x>-330 && x<145) || (x>140 && (Math.abs((x+85)%180-90)<14 || Math.abs((z+2530)%220-110)<15))) continue
    const t = 7+hash(i,3)*12
    trees.push([x,t*.5,z,t*.23,t,t*.23,'#354832'])
    shadows.push([x+t*.23,.04,z+t*.18,t*.6,.01,t*.3,'#39422b',-.58])
  }
  for(let i=0;i<27000;i++) {
    const x = hash(i,9)*9000-4500,z = hash(i,3)*9100-4550
    const h = elevation(x,z)
    if((Math.abs(x)<950 && Math.abs(z)<2450) || h<-8 || h>830 || noise(x/500,z/500)<.39) continue
    const t = 9+hash(i,8)*24
    trees.push([x,h+t*.28,z,t*.24,t,t*.24,hash(i,11)>.6?'#294634':'#385731'])
  }
  batch(town,new T.BoxGeometry(),shadows)
  batch(town,new T.ConeGeometry(1,1,4),roofs)
  batch(town,new T.BoxGeometry(),blocks)
  batch(town,new T.ConeGeometry(1,1,6),trees)
  scene.add(town)
  return town
}

function life(town) {
  const movers = []
  const paint = ['#ecd7bc','#a92a18','#35689a','#eceef0','#e5a929']
  const body = new T.BoxGeometry()
  const group = new T.Group()
  town.add(group)
  for(let i=0;i<96;i++) {
    const car = i<56, deer = i>=76
    const direction = i%2 ? 1 : -1
    const x = car ? 185+180*(i%5)+direction*4 : deer ? 88+hash(i,4)*68 : -80-hash(i,2)*117
    const color = paint[i%5]
    const parts = car ? [
      [0,.71,0,2.42,1.05,5.3,color],[0,1.56,0,2,.79,3.3,'#2f4352'],
      [0,2,0,2.1,.2,3.35,color],[0,.44,1.68,2.5,.72,.73,'#252525'],[0,.44,-1.68,2.5,.72,.73,'#252525']
    ] : deer ? [
      [0,1,0,.62,.69,1.65,'#935129'],[0,1.53,.68,.4,1,.48,'#965732'],[0,1.98,.93,.49,.42,.73,'#814624'],
      ...[-1,1].flatMap(a=>[-1,1].map(b=>[a*.22,.46,b*.57,.13,.91,.15,'#513220']))
    ] : [
      [0,1.71,0,.32,.39,.36,'#c08d71'],[0,1.14,0,.53,.78,.36,color],
      ...[-1,1].flatMap(a=>[[a*.16,.42,0,.22,.84,.24,'#202f47'],[a*.34,1.15,0,.14,.73,.17,color]])
    ]
    const actor = batch(group,body,parts)
    const limbs = []
    if(!car) {
      for(let k=deer ? 3 : 2;k<parts.length;k++) {
        const matrix = new T.Matrix4()
        actor.getMatrixAt(k,matrix)
        limbs.push([k,matrix,matrix.elements[14]])
      }
    }
    actor.rotation.y = direction<0 ? Math.PI : 0
    const speed = car ? 17+i%7 : deer ? 2.9 : 1.5
    movers.push(t => {
      const length = car ? 4620 : 1270
      const z = ((hash(i,12)*length + t*speed)%length-length/2)*direction
      actor.position.set(x, car ? 0 : Math.abs(Math.sin(t*5+i))*.08, z)
      for(const [k,matrix,rest] of limbs) {
        const side = (k%4===1 || k%4===2) ? 1 : -1
        matrix.elements[14] = rest+Math.sin(t*5+i)*side*.21
        actor.setMatrixAt(k,matrix)
      }
      if(!car) actor.instanceMatrix.needsUpdate = true
    })
  }
  return f => {
    group.visible = f.y<950 && Math.abs(local(f.z))<3500
    if(group.visible) for(const move of movers) move(f.time)
  }
}

function sky(scene) {
  const dome = new T.Mesh(new T.SphereGeometry(13000,40,24),new T.ShaderMaterial({
    side:T.BackSide,depthWrite:false,
    vertexShader:`varying vec3 ray;
      void main(){
        ray=position;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
      }`,
    fragmentShader:`varying vec3 ray;
      float hash(vec2 p){
        vec3 q=fract(vec3(p.xyx)*.1031);
        q+=dot(q,q.yzx+33.33);
        return fract((q.x+q.y)*q.z);
      }
      float cloud(vec2 p){
        vec2 i=floor(p),f=fract(p);
        f=f*f*(3.-2.*f);
        return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
      }
      void main(){
        vec3 r=normalize(ray);
        float y=max(0.,r.y);
        vec3 c=mix(vec3(.79,.87,.95),vec3(.118,.42,.78),1.-exp(-y*3.9));
        vec2 p=r.xz*2./(y+.04);
        float n=0.,w=.55;
        for(int i=0;i<6;i++){n+=cloud(p)*w;p=p*2.07+31.;w*=.51;}
        c=mix(c,vec3(.99,.99,1.),smoothstep(.53,.78,n)*smoothstep(.025,.18,y));
        float sun=max(0.,dot(r,normalize(vec3(-.54,.45,-.7))));
        gl_FragColor=vec4(c+vec3(.74,.63,.46)*(pow(sun,16.)*.46+pow(sun,1100.)),1.);
      }`
  }))
  scene.add(dome)
  return dome
}

export function createWorld(scene) {
  const dome = sky(scene)
  const town = village(scene)
  const move = life(town)
  const tiles = new Map()
  const surface = new T.MeshLambertMaterial({map:grass(),vertexColors:true})
  const water = new T.Mesh(new T.PlaneGeometry(25000,25000).rotateX(-Math.PI/2),new T.MeshPhongMaterial({color:0x146c93,shininess:50}))
  scene.fog = new T.FogExp2(0xc9deef,.000142)
  const light = new T.DirectionalLight(0xffeed1,2.25)
  light.position.set(-5,6,-3)
  scene.add(water,light,new T.HemisphereLight(0xd9edff,0xb4a894,1.56))
  let lastX,lastZ
  return f => {
    dome.position.set(f.x,f.y,f.z)
    water.position.set(f.x,-12,f.z)
    town.position.set(f.x-local(f.x),0,f.z-local(f.z))
    move(f)
    const x = Math.round(f.x/2000), z = Math.round(f.z/2000)
    if(x===lastX && z===lastZ) return
    lastX = x
    lastZ = z
    for(const [id,tile] of tiles) {
      if(Math.abs(tile.position.x/2000-x)>5 || Math.abs(tile.position.z/2000-z)>5) {
        scene.remove(tile)
        tile.geometry.dispose()
        tiles.delete(id)
      }
    }
    for(let i=x-5;i<=x+5;i++) for(let j=z-5;j<=z+5;j++) {
      const id = i+','+j
      if(tiles.has(id)) continue
      const tile = terrainTile(i*2000,j*2000,surface)
      tiles.set(id,tile)
      scene.add(tile)
    }
  }
}
