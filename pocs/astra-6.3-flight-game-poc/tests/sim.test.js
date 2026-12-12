import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createFlight,step,approach,spacing} from '../src/sim.js'
import {loadTerrain,elevation} from '../src/world.js'

const jet = () => createFlight([9,9,8])
const tick = (f,controls=[],count=1) => {
  const held = new Set(controls)
  for(let i=0;i<count && !f.crash;i++) step(f,held,1/60,elevation)
}
test.before(async t=>{
  t.mock.method(globalThis,'fetch',async () => new Response(readFileSync('public/tahoe.bin')))
  await loadTerrain()
})
test('terrain has the lake below the airfield and mountains on either side',()=>{
  assert.ok(elevation(0,-6000)<-12)
  assert.equal(elevation(0,0),0)
  for(const x of [-5600,5600]) assert.ok(elevation(x,0)>200)
})
test('a bank changes course while pitch gains altitude',()=>{
  const f = jet()
  tick(f,['ArrowRight','ArrowUp'],60)
  assert.ok(f.x>0 && f.y>590 && f.z<3450 && f.yaw<0)
})
test('guided landing reaches the nearest runway, stops and takes off again',()=>{
  const f = jet()
  f.x = spacing+3481
  approach(f)
  tick(f,[],1800)
  assert.ok(f.ground && f.gear && f.speed===0 && !f.crash)
  assert.equal(f.x,spacing)
  tick(f,['KeyW','ArrowUp'],180)
  assert.ok(f.y>0 && !f.ground && !f.crash)
})
test('manual touchdown requires gear, low speed, aligned wings and a gentle descent',()=>{
  for(const change of [{},{gear:false},{speed:120},{bank:.6},{pitch:-.45},{yaw:.8},{x:55}]) {
    const f = {...jet(),x:0,y:.02,z:900,gear:true,speed:70,pitch:-.04,...change}
    tick(f)
    assert.equal(f.ground,!Object.keys(change).length,JSON.stringify(change))
    assert.equal(Boolean(f.crash),!f.ground)
  }
})
test('canceling approach returns control before touchdown',()=>{
  const f = jet()
  approach(f)
  approach(f)
  tick(f,['ArrowUp'],60)
  assert.ok(!f.auto && f.pitch>0)
})

test('an aircraft already on the runway can accelerate before rotating',()=>{
  const f = {...jet(),ground:true,z:700,y:0,gear:true,speed:90}
  tick(f,['KeyW'],45)
  assert.ok(!f.crash && f.speed>95)
  tick(f,['ArrowUp'],30)
  assert.ok(f.y>0 && !f.ground)
})
