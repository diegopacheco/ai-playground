import * as THREE from 'three'
import { places, distance } from './campaign.js'

const W = 1536,
  H = 1024
const clamp = (v, a, b) => Math.max(a, Math.min(b, v))
const el = (id) => document.getElementById(id)
const bounds = {
  home: [175, 130, 505, 465],
  keep: [1260, 30, 1500, 240],
  mine: [600, 53, 799, 200],
  tower: [1355, 620, 1492, 900],
  mill: [125, 593, 290, 766],
}
const cells = [
  [0, 0, 402, 430],
  [413, 0, 423, 428],
  [851, 0, 403, 427],
  [10, 465, 386, 318],
  [415, 473, 421, 320],
  [855, 434, 395, 358],
]
export async function createWorld(select) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const canvas = el('map')
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false })
  const scene = new THREE.Scene()
  const camera = new THREE.OrthographicCamera(0, W, H, 0, 1, 200)
  camera.position.z = 100
  const loader = new THREE.TextureLoader()
  const [land, sheet] = await Promise.all(
    ['valley', 'sprites'].map((name) => loader.loadAsync('./' + name + '.png')),
  )
  function pixel(t) {
    t.colorSpace = THREE.SRGBColorSpace
    t.minFilter = t.magFilter = THREE.NearestFilter
    t.generateMipmaps = false
    return t
  }
  const terrain = new THREE.Mesh(
    new THREE.PlaneGeometry(W, H),
    new THREE.MeshBasicMaterial({ map: pixel(land) }),
  )
  terrain.position.set(W / 2, H / 2, 0)
  scene.add(terrain)
  const art = cells.map(([x, y, w, h]) => {
    const t = pixel(sheet.clone())
    t.repeat.set(w / 1254, h / 1254)
    t.offset.set(x / 1254, 1 - (y + h) / 1254)
    return t
  })
  function draw(width, height, paint) {
    const c = document.createElement('canvas')
    c.width = width
    c.height = height
    paint(c.getContext('2d'))
    return pixel(new THREE.CanvasTexture(c))
  }
  function sprite(map, w, h, z) {
    const obj = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthWrite: false }))
    obj.scale.set(w, h, 1)
    obj.renderOrder = z
    obj.position.z = z
    scene.add(obj)
    return obj
  }
  function place(obj, x, y) {
    obj.position.x = x
    obj.position.y = H - y
  }
  const ellipse = (ring) =>
    draw(52, 18, (c) => {
      c.beginPath()
      c.ellipse(26, 9, 24, 7, 0, 0, 7)
      c.fillStyle = '#20130f88'
      c.fill()
      if (ring) {
        c.strokeStyle = '#592505'
        c.lineWidth = 4
        c.stroke()
        c.strokeStyle = '#ffeb46'
        c.lineWidth = 2
        c.stroke()
      }
    })
  const shade = ellipse(false)
  const hero = sprite(art[0], 126, 135, 6)
  const halo = sprite(ellipse(true), 139, 49, 5)
  const pointer = sprite(
    draw(17, 12, (c) => {
      for (let i = 0; i < 8; i++) {
        c.fillStyle = '#49200c'
        c.fillRect(i, i, 17 - i * 2, 5)
      }
      for (let i = 1; i < 7; i++) {
        c.fillStyle = i === 1 ? '#fffec4' : '#ffce20'
        c.fillRect(i + 2, i + 1, 13 - i * 2, 2)
      }
    }),
    45,
    32,
    7,
  )
  const star = draw(9, 9, (c) => {
    c.fillStyle = '#fff69c'
    c.fillRect(4, 0, 1, 9)
    c.fillRect(0, 4, 9, 1)
    c.fillStyle = 'white'
    c.fillRect(3, 3, 3, 3)
  })
  const pieces = []
  for (const [id, [x, y, , icon]] of Object.entries(places)) {
    if (!icon) continue
    const w = icon === 1 ? 118 : icon === 2 ? 82 : 66
    const h = (w * cells[icon][3]) / cells[icon][2]
    const unit = sprite(art[icon], w, h, 3)
    const shadow = sprite(shade, w * 1.12, w * 0.34, 1)
    place(unit, x, y - h / 2 + 6)
    place(shadow, x, y)
    const glint = icon >= 3 ? sprite(star, 22, 22, 4) : null
    if (glint) place(glint, x + w * 0.29, y - h + 10)
    pieces.push({ id, unit, shadow, glint })
  }
  let x = W / 2,
    y = H / 2,
    vw = W,
    vh = H,
    zoom = 1,
    game,
    drag,
    moving = false
  const rider = [...places.start]
  function pan(cx, cy) {
    x = clamp(cx, vw / 2, W - vw / 2)
    y = clamp(cy, vh / 2, H - vh / 2)
    camera.left = x - vw / 2
    camera.right = x + vw / 2
    camera.top = H - y + vh / 2
    camera.bottom = H - y - vh / 2
    camera.updateProjectionMatrix()
    Object.assign(el('view').style, {
      left: (100 * camera.left) / W + '%',
      top: (100 * (y - vh / 2)) / H + '%',
      width: (100 * vw) / W + '%',
      height: (100 * vh) / H + '%',
    })
  }
  function resize() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight
    renderer.setSize(w, h, false)
    const ratio = w / h
    vw = Math.min(W, H * ratio * 1.06) / zoom
    vh = Math.min(H, (W / ratio) * 1.12) / zoom
    pan(x, y)
    el('minus').disabled = zoom <= 1
    el('plus').disabled = zoom >= 2.4
  }
  function center() {
    pan(rider[0], rider[1] - 60)
  }
  function magnify(n) {
    zoom = clamp(zoom + n, 1, 2.4)
    resize()
  }
  new ResizeObserver(resize).observe(canvas)
  el('plus').onclick = () => magnify(0.35)
  el('minus').onclick = () => magnify(-0.35)
  el('center').onclick = center
  el('mini').onclick = (e) => {
    if (!e.detail) return center()
    const r = el('mini').getBoundingClientRect()
    pan((W * (e.clientX - r.left)) / r.width, (H * (e.clientY - r.top)) / r.height)
  }
  el('mini').onkeydown = (e) => {
    if (e.key === 'Enter') center()
  }
  canvas.onwheel = (e) => {
    e.preventDefault()
    magnify(-Math.sign(e.deltaY) * 0.18)
  }
  function target(e) {
    const r = canvas.getBoundingClientRect()
    const a = x + ((e.clientX - r.left) / r.width - 0.5) * vw
    const b = y + ((e.clientY - r.top) / r.height - 0.5) * vh
    for (const [id, [l, t, right, bot]] of Object.entries(bounds)) {
      if (a >= l && a <= right && b >= t && b <= bot) return id
    }
    let best = Infinity,
      found
    for (const [id, [px, py, , icon]] of Object.entries(places)) {
      const visible = icon && !game.claimed.includes(id)
      const dy = visible ? (icon === 1 ? 105 : icon === 2 ? 75 : 48) : id === game.at ? 125 : 0
      const d = distance([a, b], [px, clamp(b, py - dy, py)])
      if (d < best) {
        best = d
        found = id
      }
    }
    return found
  }
  canvas.onpointerdown = (e) => {
    if (moving || !e.isPrimary) return
    canvas.setPointerCapture(e.pointerId)
    el('hint').hidden = true
    drag = { x, y, a: e.clientX, b: e.clientY }
  }
  canvas.onpointermove = (e) => {
    if (!e.isPrimary || moving) return
    if (drag) {
      const dx = drag.a - e.clientX,
        dy = drag.b - e.clientY
      if (Math.hypot(dx, dy) > 6) drag.active = true
      if (drag.active)
        pan(drag.x + (dx * vw) / canvas.clientWidth, drag.y + (dy * vh) / canvas.clientHeight)
    } else if (e.pointerType === 'mouse') {
      const id = target(e),
        tip = el('hint')
      tip.hidden = false
      tip.textContent = id === game.at ? 'Sir Aldric' : places[id][2]
      tip.style.left = clamp(e.offsetX + 16, 5, canvas.clientWidth - tip.offsetWidth - 6) + 'px'
      tip.style.top = Math.max(3, e.offsetY - 48) + 'px'
    }
  }
  canvas.onpointerleave = () => (el('hint').hidden = true)
  canvas.onpointercancel = () => (drag = null)
  canvas.onpointerup = (e) => {
    if (!drag || !e.isPrimary) return
    if (!drag.active) select(target(e))
    drag = null
  }
  const dot = draw(7, 7, (c) => {
    c.fillStyle = '#643511'
    c.fillRect(0, 0, 7, 7)
    c.fillStyle = '#ffeb43'
    c.fillRect(1, 1, 5, 5)
  })
  const dots = []
  function points(path) {
    return [places[game.at], ...path.flatMap((p) => [...p.via, places[p.id]])]
  }
  function preview(path) {
    const nodes = points(path)
    let n = 0
    for (let i = 1; i < nodes.length; i++) {
      const a = nodes[i - 1],
        b = nodes[i],
        length = distance(a, b)
      for (let t = 0; t < 1; t += 23 / length) {
        const d = (dots[n] ??= sprite(dot, 12, 12, 2))
        d.visible = true
        place(d, a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        n++
      }
    }
    for (; n < dots.length; n++) dots[n].visible = false
  }
  function sync(state, focus = false) {
    game = state
    const [px, py] = places[game.at]
    rider[0] = game.battle ? px - 114 : px
    rider[1] = py
    if (game.battle) {
      hero.material.map.repeat.x = 402 / 1254
      hero.material.map.offset.x = 0
    }
    for (const { id, unit, shadow } of pieces) unit.visible = shadow.visible = !game.claimed.includes(id)
    if (focus) center()
  }
  async function walk(path) {
    moving = true
    const nodes = points(path)
    if (!reduced.matches) {
      for (let i = 1; i < nodes.length; i++) {
        const a = nodes[i - 1],
          b = nodes[i]
        const start = performance.now()
        hero.material.map.repeat.x = Math.abs(hero.material.map.repeat.x) * (a[0] > b[0] ? -1 : 1)
        hero.material.map.offset.x = a[0] > b[0] ? 402 / 1254 : 0
        await new Promise((done) => {
          function tick(now) {
            const t = clamp(((now - start) * 0.8) / distance(a, b), 0, 1)
            rider[0] = a[0] + (b[0] - a[0]) * t
            rider[1] = a[1] + (b[1] - a[1]) * t
            center()
            if (t < 1) requestAnimationFrame(tick)
            else done()
          }
          requestAnimationFrame(tick)
        })
      }
    }
    moving = false
  }
  const marker = el('mini').querySelector('b')
  let lastFrame = -100
  function frame(time) {
    if (!moving && !drag && time - lastFrame < 33) return
    lastFrame = time
    if (reduced.matches) time = 0
    const [a, b] = rider
    place(hero, a, b - 60 - (moving ? Math.abs(Math.sin(time / 55)) * 9 : 0))
    place(halo, a, b)
    place(pointer, a, b - 154 + 4 * Math.sin(time / 235))
    pointer.visible = !moving
    marker.style.left = (a / W) * 100 + '%'
    marker.style.top = (b / H) * 100 + '%'
    pieces.forEach(({ glint, unit }, i) => {
      if (glint) glint.visible = unit.visible && Math.sin(time / 260 + i * 17) > 0.45
    })
    renderer.render(scene, camera)
  }
  resize()
  renderer.setAnimationLoop(frame)
  return { preview, walk, sync, center }
}
