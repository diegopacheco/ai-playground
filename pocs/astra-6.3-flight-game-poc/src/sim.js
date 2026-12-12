export const spacing = 24000
export const clamp = (x,min,max) => Math.min(max,Math.max(min,x))
export const local = x => x - spacing*Math.round(x/spacing)

export function createFlight([speed,agility,armor]) {
  return {x:0,y:590,z:3450,yaw:0,pitch:0,bank:0,speed:175,maxSpeed:speed*34,agility:agility*.08,
    gear:false,ground:false,auto:false,health:armor*10,maxHealth:armor*10,score:0,time:0,crash:''}
}

export function approach(f) {
  if(f.ground) return
  f.auto = !f.auto
  if(!f.auto) return
  f.x -= local(f.x)
  f.z += 2600-local(f.z)
  Object.assign(f,{speed:92,y:150,yaw:0,bank:0,pitch:-.091,gear:true})
}

export function step(f,buttons,dt,height) {
  const axis = (a,b) => Number(buttons.has(a))-Number(buttons.has(b))
  const steer = axis('ArrowRight','ArrowLeft')
  const tilt = axis('ArrowUp','ArrowDown')
  const power = axis('KeyW','KeyS')
  f.time += dt
  if(f.auto) {
    f.speed = Math.max(70,f.speed-dt*1.8)
    f.pitch = -Math.min(.092, f.y*.006+.024)
  } else {
    f.speed = clamp(f.speed+dt*power*(power<0 ? 48 : 31), f.ground ? 0 : 45, f.maxSpeed)
    f.bank += ((f.ground ? 0 : steer*1.12)-f.bank)*Math.min(1,dt*3.6)
    f.yaw -= (f.ground ? steer*.48 : Math.sin(f.bank)*f.agility)*dt
    if(f.ground && f.speed>=67 && tilt>0) {
      f.ground = false
      f.pitch = .12
    }
    if(!f.ground) {
      f.pitch = clamp(f.pitch+dt*tilt*.52,-1.15,1.15)
      if(!tilt) f.pitch *= Math.exp(-dt*1.6)
      if(f.speed<60) f.pitch -= dt*.32
    }
  }
  const distance = dt*f.speed*Math.cos(f.pitch)
  f.x -= Math.sin(f.yaw)*distance
  f.z -= Math.cos(f.yaw)*distance
  f.y = Math.min(7600,f.y+dt*f.speed*Math.sin(f.pitch))
  if(f.ground && !power) f.speed = Math.max(0,f.speed-12*dt)
  const ground = Math.max(-12,height(f.x,f.z))
  if(f.y > ground) return
  const strip = Math.abs(local(f.x))<=44 && Math.abs(local(f.z))<=1450
  if(!strip) f.crash = 'Terrain impact'
  else if(f.ground) return
  else if(!f.gear || f.speed>95 || f.pitch*f.speed < -7 || Math.abs(f.bank)>.26 || Math.abs(Math.sin(f.yaw))>.22) f.crash = 'Hard landing'
  else Object.assign(f,{ground:true,auto:false,pitch:0,bank:0,y:0})
}
