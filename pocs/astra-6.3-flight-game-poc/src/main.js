import './game.css'
import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { loadTerrain } from './world.js'
import { setupFlight } from './flight.js'

const $ = id => document.getElementById(id)
const renderer = new T.WebGLRenderer({canvas:$('view'), alpha:true, antialias:true})
const touch = matchMedia('(any-pointer: coarse)').matches
renderer.setPixelRatio(Math.min(devicePixelRatio, touch ? 1.25 : 1.75))
if(!document.fullscreenEnabled) $('full').remove()
renderer.shadowMap.enabled = true
renderer.shadowMap.type = T.PCFShadowMap
const showroom = new T.Scene()
const camera = new T.PerspectiveCamera(26, 1, .1, 150)
const sun = new T.DirectionalLight(0xfff5e3, 2.35)
sun.position.set(3,22,-10)
sun.castShadow = true
sun.shadow.mapSize.setScalar(touch ? 1024 : 2048)
Object.assign(sun.shadow.camera,{left:-15,right:15,top:15,bottom:-15})
sun.shadow.normalBias = .018
sun.shadow.bias = -.00013
sun.shadow.radius = 3
const shadow = new T.Mesh(new T.PlaneGeometry(90,90),new T.ShadowMaterial({opacity:.48,color:0x111828}))
shadow.rotation.x = -Math.PI / 2
shadow.receiveShadow = true
const fill = new T.DirectionalLight(0xd9efff,1.08)
fill.position.set(-8,4,-3)
showroom.add(shadow,fill,sun,new T.HemisphereLight(0xc9e2ff,0xbaa895,1.28))

const jets = [
  {id:'f22',code:'F-22',name:'Raptor',ratings:[9,9,8]},
  {id:'f16',code:'F-16',name:'Falcon',ratings:[8,10,7]},
  {id:'f15',code:'F-15',name:'Eagle',ratings:[10,7,10]}
]
const shades = {Titanium:'#949faa',Graphite:'#333e4c',Arctic:'#fafbfd',Cobalt:'#285891',Crimson:'#b93430',Olive:'#677556'}
const loader = new GLTFLoader()
let selected = 0
let rotation = 0
let flying = false
let held = false

function preview() {
  const aspect = innerWidth / innerHeight
  renderer.setSize(innerWidth,innerHeight,false)
  camera.aspect = aspect
  const compact = aspect < .95
  const distance = Math.max(17.4/.46, (compact ? 20 : 30.2)/aspect/.46)
  camera.position.set(-.787,.29,-.616).normalize().multiplyScalar(compact ? distance*1.03 : Math.max(28, distance*.92))
  camera.position.y += 2
  camera.lookAt(0,2,0)
  camera.setViewOffset(innerWidth,innerHeight,innerWidth*(compact ? 0 : -.107),innerHeight*(compact ? -.018 : -.006),innerWidth,innerHeight)
  jets[selected].model.rotation.y = rotation
  renderer.render(showroom,camera)
}

function pick(index) {
  selected = index
  rotation = 0
  const jet = jets[index]
  jets.forEach((plane,i) => {
    plane.model.visible = i === index
    plane.button.setAttribute('aria-pressed',i === index)
  })
  $('code').textContent = jet.code
  $('name').textContent = jet.name
  $('ratings').replaceChildren()
  jet.ratings.forEach((value,i) => {
    const stat = document.createElement('div')
    stat.className = 'stat'
    stat.textContent = ['Speed','Agility','Armor'][i]
    const bar = document.createElement('div')
    bar.className = 'bar'
    bar.setAttribute('aria-label',value+' out of 10')
    for(let n=0;n<10;n++) {
      const part = document.createElement('span')
      if(n<value) part.className = 'on'
      bar.append(part)
    }
    stat.append(bar)
    $('ratings').append(stat)
  })
  paint(jet.color)
}

function paint(color) {
  const jet = jets[selected]
  jet.color = color
  const tint = new T.Color(shades[color])
  jet.model.traverse(o => {
    if(!o.isMesh) return
    const mat = o.material
    if(mat.name === 'Airframe') mat.color.copy(tint)
    if(mat.name === 'Panel') mat.color.copy(tint).multiplyScalar(.65)
    if(mat.name === 'Edge') mat.color.copy(tint).lerp(new T.Color('white'),.19)
  })
  for(const button of $('colors').children) button.setAttribute('aria-pressed',button.title === color)
  preview()
}

async function load() {
  await loadTerrain()
  const env = await new T.TextureLoader().loadAsync('./apron.webp')
  env.mapping = T.EquirectangularReflectionMapping
  env.colorSpace = T.SRGBColorSpace
  showroom.environment = env
  showroom.environmentIntensity = .39
  await Promise.all(jets.map(async jet => {
    jet.model = (await loader.loadAsync('./'+jet.id+'.glb')).scene
    jet.model.traverse(o => {
      if(!o.isMesh) return
      o.castShadow = o.receiveShadow = true
      if(o.material.name === 'Glass') {
        o.material.color.set('#916130')
        o.material.roughness = .16
      }
    })
    jet.color = 'Titanium'
  }))
  const thumb = new T.OrthographicCamera(-11,11,5,-5,.1,100)
  thumb.position.set(-25,10,-10)
  thumb.lookAt(0,2.4,0)
  renderer.setSize(440,200,false)
  shadow.visible = false
  for(const [i,jet] of jets.entries()) {
    jet.model.getObjectByName('Gear').visible = false
    showroom.add(jet.model)
    renderer.render(showroom,thumb)
    const card = document.createElement('button')
    card.className = 'card'
    const img = new Image()
    img.src = renderer.domElement.toDataURL()
    img.alt = ''
    const label = document.createElement('b')
    label.textContent = jet.code+' '+jet.name
    card.append(img,label)
    card.onclick = () => pick(i)
    jet.button = card
    $('fleet').append(card)
    jet.model.getObjectByName('Gear').visible = true
    jet.model.visible = false
  }
  shadow.visible = true
  for(const [name,color] of Object.entries(shades)) {
    const button = document.createElement('button')
    button.title = name
    button.setAttribute('aria-label',name)
    button.style.setProperty('--color',color)
    button.onclick = () => paint(name)
    $('colors').append(button)
  }
  pick(0)
  $('fly').disabled = false
  setupFlight(renderer,env,() => {
    flying = !flying
    $('hud').hidden = !flying
    $('hangar').hidden = flying
    document.body.classList.toggle('flying',flying)
    if(!flying) preview()
    return jets[selected]
  })
}
$('view').onpointerdown = e => {
  held = true
  $('view').setPointerCapture(e.pointerId)
}
$('view').onlostpointercapture = () => held = false
$('view').onpointermove = e => {
  if(held && !flying) {
    rotation += e.movementX*.009
    preview()
  }
}
if($('full')) $('full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()
window.addEventListener('resize',() => {
  if(!flying && jets[selected].button) preview()
})
load().catch(error => {
  $('fly').textContent = 'Load failed'
  console.error(error)
})
