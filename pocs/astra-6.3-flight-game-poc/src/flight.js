import * as T from 'three'
import { createFlight, approach, step, local, clamp } from './sim.js'
import { createWorld, elevation } from './world.js'

const $ = id => document.getElementById(id)
const direction = new T.Vector3()
const position = new T.Vector3()
const camera = new T.PerspectiveCamera(58,1,.9,16000)
const scene = new T.Scene()
const held = new Set()
const touch = matchMedia('(any-pointer: coarse)').matches
const hints = touch
  ? ['Landed · Hold + and Climb','Final approach · Tap Land to cancel','Hold Fire · Tap Land to land']
  : ['Landed   ·   W + ↑ to take off','Final approach   ·   L to cancel','Space to fire   ·   L to land']
const effects = []
let sound,engine,volume
let enabled = true

function startSound() {
  if(!enabled) return
  if(sound) return sound.resume()
  sound = new AudioContext()
  engine = sound.createOscillator()
  engine.type = 'triangle'
  volume = sound.createGain()
  volume.gain.value = .045
  engine.connect(volume).connect(sound.destination)
  engine.start()
}

function beep(hz) {
  if(!sound || !enabled) return
  const osc = sound.createOscillator(), gain = sound.createGain()
  osc.frequency.value = hz
  osc.frequency.exponentialRampToValueAtTime(hz*.3,sound.currentTime+.2)
  gain.gain.value = .08
  gain.gain.exponentialRampToValueAtTime(.001,sound.currentTime+.24)
  osc.connect(gain).connect(sound.destination)
  osc.start()
  osc.stop(sound.currentTime+.25)
}

const pulseShape = new T.CylinderGeometry(.34,.34,1,6).rotateX(Math.PI/2)
const burstShape = new T.IcosahedronGeometry(1,1)
function flash(from,to,hostile,burst=false) {
  const mesh = new T.Mesh(burst ? burstShape : pulseShape,new T.MeshBasicMaterial({
    color:hostile || burst ? 0xff5624 : 0x61f4ff,transparent:true
  }))
  mesh.position.lerpVectors(from,to,.5)
  if(!burst) {
    mesh.scale.z = from.distanceTo(to)
    mesh.lookAt(to)
  }
  effects.push({mesh,burst})
  scene.add(mesh)
}

function animateEffects(dt) {
  for(let i=effects.length-1;i>=0;i--) {
    const {mesh,burst} = effects[i]
    if(burst) mesh.scale.addScalar(100*dt)
    mesh.material.opacity -= dt*(burst ? 2.2 : 6)
    if(mesh.material.opacity<=0) {
      scene.remove(mesh)
      mesh.material.dispose()
      effects.splice(i,1)
    }
  }
}

function drone() {
  const mesh = new T.Group()
  const red = new T.MeshStandardMaterial({color:0xdd351c})
  for(const side of [-1,1]) {
    const wing = new T.Mesh(new T.BoxGeometry(15,1.7,6),red)
    wing.position.x = side*6
    wing.rotation.y = -side*.46
    mesh.add(wing)
  }
  const hull = new T.Mesh(new T.OctahedronGeometry(),new T.MeshStandardMaterial({color:0x272e37}))
  hull.scale.set(5,4,12)
  mesh.add(hull)
  scene.add(mesh)
  return {mesh}
}
function spawn(d,f,i) {
  const offset = [0,-.54,.7][i]+f.yaw
  const range = 420+i*240
  d.mesh.position.set(f.x-Math.sin(offset)*range,f.y+18*i,f.z-Math.cos(offset)*range)
  d.mesh.visible = true
  d.health = 3
  d.attack = f.time+4+i
}

export function setupFlight(renderer,env,toggle) {
  let f,plane,updateWorld,paused=false,nose=false,last,raf,nextShot,hit
  const exhaust = new T.MeshBasicMaterial({color:0xff8b47,transparent:true,blending:T.AdditiveBlending,depthWrite:false})
  const flame = new T.ConeGeometry(.61,5,24).rotateX(Math.PI/2)
  const drones = [drone(),drone(),drone()]
  const dialog = $('dialog')
  scene.environment = env
  scene.environmentIntensity = .36
  const shadow = new T.Mesh(new T.CircleGeometry(1,28).rotateX(-Math.PI/2),
    new T.MeshBasicMaterial({color:0x0b1621,transparent:true}))
  shadow.scale.set(7,1,9)
  scene.add(shadow)
  function resize() {
    if(!f) return
    renderer.setSize(innerWidth,innerHeight,false)
    camera.aspect = innerWidth/innerHeight
    camera.updateProjectionMatrix()
  }
  window.addEventListener('resize',resize)

  function display() {
    position.set(f.x,f.y,f.z)
    plane.position.copy(position)
    plane.rotation.set(f.pitch,f.yaw,-f.bank,'YXZ')
    plane.getObjectByName('Gear').visible = f.gear
    plane.visible = !nose
    direction.set(0,0,-1).applyQuaternion(plane.quaternion)
    const up = new T.Vector3(0,1,0).applyQuaternion(plane.quaternion)
    shadow.visible = Math.abs(local(f.x))<44 && Math.abs(local(f.z))<1450 && f.y<90
    shadow.position.set(f.x,.09,f.z)
    shadow.material.opacity = .48*(1-f.y/90)
    const distance = Math.max(31,23/camera.aspect)
    camera.position.copy(position).addScaledVector(direction,nose ? 6 : -distance)
    camera.position.y += nose ? 3.3 : distance*.37
    camera.position.y = Math.max(camera.position.y,elevation(camera.position.x,camera.position.z)+3)
    camera.up.set(0,1,0).lerp(up,nose ? 1 : .28)
    camera.lookAt(position.clone().addScaledVector(direction,120))
    camera.updateMatrixWorld()
    updateWorld(f)
    exhaust.opacity = f.ground ? 0 : (held.has('KeyW') ? .78 : .16)+.05*Math.sin(f.time*40)
    if(engine) engine.frequency.value = 36+f.speed*.29
  }

  function combat(dt) {
    animateEffects(dt)
    const marker = $('target')
    marker.hidden = true
    const cross = $('aim')
    const aim = position.clone().addScaledVector(direction,480).project(camera)
    cross.style.top = (1-aim.y)*50+'%'
    cross.style.left = (aim.x+1)*50+'%'
    cross.hidden = f.ground || f.auto
    let target, best = -2,range
    for(const [i,d] of drones.entries()) {
      const point = d.mesh.position
      if(f.ground || f.auto || f.y<120 || d.respawn>f.time) {
        d.mesh.visible = false
        continue
      }
      if(!d.mesh.visible || point.distanceTo(position)>1700) spawn(d,f,i)
      const delta = point.clone().sub(position)
      const dist = delta.length()
      const score = delta.normalize().dot(direction)
      const run = score>.42 && dist<780
      if(run) {
        point.addScaledVector(direction,dt*f.speed*.7)
        point.x += Math.cos(f.time*1.3+i)*dt*28
      } else {
        point.addScaledVector(delta,-dt*148)
      }
      point.y = Math.max(point.y,elevation(point.x,point.z)+50)
      d.mesh.lookAt(position)
      if(dist<690 && f.time>d.attack) {
        d.attack = f.time+5
        flash(point,position,true)
        f.health -= 5
        hit = f.time+.48
        beep(110)
        if(f.health<=0) f.crash = 'Armor depleted'
      }
      if(score>best) {
        target = d
        best = score
        range = dist
      }
    }
    const locked = best>.979 && range<950
    cross.classList.toggle('locked',locked)
    if(target) {
      marker.hidden = false
      const p = target.mesh.position.clone().project(camera)
      const behind = p.z>1
      marker.style.left = clamp((behind ? 1-p.x : 1+p.x)*50,9,91)+'%'
      const top = touch ? 100*120/innerHeight : 19
      const bottom = touch ? 100-100*165/innerHeight : 81
      marker.style.top = clamp((behind ? 1.8 : 1-p.y)*50,top,bottom)+'%'
      marker.textContent = (behind ? 'Behind ' : '')+Math.round(range)+' m'
      marker.classList.toggle('locked',locked)
    }
    if(held.has('Space') && !cross.hidden && f.time>=nextShot) {
      nextShot = f.time+.18
      const to = locked ? target.mesh.position : position.clone().addScaledVector(direction,950)
      flash(position.clone().addScaledVector(direction,8),to,false)
      beep(700)
      if(locked && --target.health===0) {
        flash(to,to,true,true)
        f.score++
        target.respawn = f.time+5
        target.mesh.visible = false
      }
    }
  }

  function frame(now) {
    const dt = Math.min((now-last)/1000,.38)
    last = now
    for(let remaining=dt;remaining>0 && !f.crash;remaining-=1/90) {
      step(f,held,Math.min(remaining,1/90),elevation)
    }
    display()
    combat(dt)
    const altitude = Math.round(f.y-Math.max(elevation(f.x,f.z),-12))
    $('heading').textContent = String((Math.round(-f.yaw*180/Math.PI)%360+360)%360).padStart(3,'0')+'°'
    $('info').textContent = 'Drones  '+f.score+'     /     Armor  '+Math.max(0,Math.round(f.health/f.maxHealth*100))+'%'
    $('instruments').textContent = Math.round(f.speed)+' m/s     |     '+Math.max(0,altitude)+' m AGL     |     Gear '+(f.gear ? 'down' : 'up')
    $('alert').textContent = f.ground ? hints[0] : f.auto ? hints[1] :
      hit>f.time ? 'Taking damage' : altitude<90 ? 'Low altitude' : f.time<7 ? hints[2] : ''
    renderer.render(scene,camera)
    if(f.crash) menu()
    else raf = requestAnimationFrame(frame)
  }

  function start() {
    f = createFlight(plane.userData.ratings)
    drones.forEach((d,i) => {
      d.respawn = 0
      spawn(d,f,i)
    })
    hit = nextShot = 0
    nose = false
    resize()
    resume()
  }

  function menu() {
    paused = true
    cancelAnimationFrame(raf)
    held.clear()
    sound?.suspend()
    $('title').textContent = f?.crash || (f ? 'Flight paused' : 'Flight controls')
    $('message').textContent = f?.crash ? 'Drones downed · '+f.score : ''
    $('guide').hidden = !!f?.crash
    $('resume').textContent = f?.crash ? 'Fly again' : f ? 'Resume flight' : 'Got it'
    $('back').hidden = !f
    dialog.showModal()
  }

  function resume() {
    dialog.close()
    paused = false
    if(!f) return
    startSound()
    last = performance.now()
    raf = requestAnimationFrame(frame)
  }
  $('help').onclick = $('pause').onclick = menu
  $('resume').onclick = () => f?.crash ? start() : resume()
  dialog.oncancel = e => {
    e.preventDefault()
    if(!f?.crash) resume()
  }
  $('back').onclick = () => {
    dialog.close()
    animateEffects(1)
    scene.remove(plane)
    f = null
    paused = false
    renderer.shadowMap.enabled = true
    toggle()
  }
  $('audio').onclick = () => {
    enabled = !enabled
    $('audio').setAttribute('aria-pressed',enabled)
    $('waves').setAttribute('d',enabled ? 'M16 8q4 4 0 8m3-11q6 7 0 14' : 'M16 9l6 6m0-6-6 6')
    if(!enabled) sound?.suspend()
    else if(f && !paused) startSound()
  }
  $('fly').onclick = () => {
    const jet = toggle()
    if(!updateWorld) updateWorld = createWorld(scene)
    plane = jet.model.clone()
    plane.userData.ratings = jet.ratings
    for(const x of jet.id==='f16' ? [0] : [-1.27,1.27]) {
      const plume = new T.Mesh(flame,exhaust)
      plume.position.set(x,2.24,11)
      plane.add(plume)
    }
    scene.add(plane)
    renderer.shadowMap.enabled = false
    start()
  }

  function press(code) {
    if(!f || paused) return
    if(code==='Escape') menu()
    else if(code==='KeyC') nose = !nose
    else if(code==='KeyG' && !f.ground && !f.auto) f.gear = !f.gear
    else if(code==='KeyL') approach(f)
    else held.add(code)
  }
  window.addEventListener('keydown',e => {
    if(!f || paused) return
    if(e.code==='Space' || e.code.startsWith('Arrow') || e.code==='Escape') e.preventDefault()
    if(!e.repeat) press(e.code)
  })
  window.addEventListener('keyup',e => held.delete(e.code))
  window.addEventListener('blur',() => {
    if(f && !paused) menu()
  })
  for(const button of document.querySelectorAll('[data-input]')) {
    button.onpointerdown = e => {
      button.setPointerCapture(e.pointerId)
      press(button.dataset.input)
    }
    button.onpointerup = button.onpointercancel = button.onlostpointercapture = () => held.delete(button.dataset.input)
  }
}
