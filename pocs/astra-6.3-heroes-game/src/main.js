import '@fontsource/jersey-10/latin-400.css'
import {
  fresh,
  resources,
  units,
  places,
  route,
  arrive,
  endTurn,
  recruit,
  cast,
  fight,
  power,
  intent,
} from './campaign.js'
import { icon, sprite, goods } from './icons.js'
import { createWorld } from './world.js'

const $ = (q) => document.querySelector(q)
const dialog = $('dialog')
const save = 'crownfall.v1'
let game = fresh(),
  world,
  travel = [],
  busy = false,
  timer,
  audio,
  muted = false
try {
  game = JSON.parse(localStorage.getItem(save)) || game
  muted = localStorage.getItem('silent') === 'true'
} catch {}
function tone(hz = 550) {
  if (muted || !window.AudioContext) return
  audio ??= new AudioContext()
  const osc = audio.createOscillator(),
    gain = audio.createGain()
  osc.type = 'triangle'
  osc.frequency.value = hz
  osc.connect(gain).connect(audio.destination)
  gain.gain.setValueAtTime(0.12, audio.currentTime)
  gain.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.23)
  osc.start()
  osc.stop(audio.currentTime + 0.25)
}
function notice(text) {
  clearTimeout(timer)
  $('#notice').hidden = false
  $('#notice').textContent = text
  timer = setTimeout(() => ($('#notice').hidden = true), 2500)
}
function update(focus = false) {
  world.sync(game, focus)
  $('#stock').innerHTML = game.stock
    .map(
      (n, i) =>
        `<span title="${resources[i]}" aria-label="${n} ${resources[i]}">${goods[i]}${n.toLocaleString('en-US')}</span>`,
    )
    .join('')
  $('#date span').textContent = 'Day ' + game.day + ' / 14'
  $('#health span').textContent = game.health + ' / 100'
  $('#health .meter div').style.width = game.health + '%'
  $('#rank').textContent = 'Level ' + game.level + ' Knight'
  $('#move span').textContent = game.move + ' / ' + Math.max(12, game.move)
  $('#track div').style.width = Math.min(100, (game.move / 12) * 100) + '%'
  $('#army').innerHTML = game.army
    .map(
      (n, i) =>
        `<button data-unit="${i}" title="${units[i].name}" aria-label="${n} ${units[i].name}">${sprite(i ? i + 6 : 0)}<span>${n}</span></button>`,
    )
    .join('')
  $('#sound').innerHTML = icon(muted ? 'mute' : 'sound')
  $('#sound').setAttribute('aria-pressed', !muted)
  try {
    localStorage.setItem(save, JSON.stringify(game))
    localStorage.setItem('silent', muted)
  } catch {
    notice('Storage unavailable. Progress lasts until reload.')
  }
}
function close() {
  dialog.close()
  $('#hint').hidden = true
}
function panel(title, body, actions, locked = false) {
  $('#hint').hidden = true
  $('article').innerHTML =
    `${locked ? '' : '<button id="close" aria-label="Close">×</button>'}<h2>${title}</h2>${body}<footer></footer>`
  dialog.oncancel = (e) => {
    if (locked) e.preventDefault()
  }
  if (!locked) $('#close').onclick = close
  for (const [label, fn, disabled] of actions) {
    const btn = document.createElement('button')
    btn.innerHTML = label
    btn.disabled = !!disabled
    btn.onclick = () => {
      tone()
      fn()
    }
    $('footer').append(btn)
  }
  if (!dialog.open) dialog.showModal()
}
function cancel() {
  travel = []
  world.preview([])
  $('#route').hidden = true
}
function select(id) {
  if (busy) return
  if (id === game.at) {
    cancel()
    if (id === 'home') return castle()
    return hero()
  }
  if (travel.at(-1)?.id === id) return go()
  cancel()
  $('#notice').hidden = true
  travel = route(game, id)
  if (!travel.length) return notice('Too far today. End your turn or cast Haste.')
  const last = travel.at(-1)
  const name = places[last.id][2]
  $('#route span').textContent = name + ' • ' + last.cost + ' moves' + (last.id === id ? '' : ' (stop)')
  $('#route').hidden = false
  world.preview(travel)
  tone(430)
}
async function go() {
  if (busy || !travel.length) return
  const path = travel
  cancel()
  $('#hint').hidden = true
  busy = true
  document.body.inert = true
  await world.walk(path)
  document.body.inert = false
  busy = false
  const msg = arrive(game, path.at(-1))
  update(true)
  tone(game.battle ? 140 : 700)
  if (game.battle) battle()
  else if (game.at === 'home') castle()
  else notice(msg)
}
function plan(id) {
  close()
  world.center()
  select(id)
}
function hero() {
  panel(
    'Sir Aldric',
    `<div class="bust">${sprite(6)}</div>
    <p>Level ${game.level} Knight • ${game.health} / 100 health</p>
    <p>Army power ${power(game)} • ${game.move} moves left</p>
    <p>${places[game.at][2]}${game.ward ? ' • Ward active' : ''}</p>
    <p>Each victory grants one level, 600 gold and 3 ore.</p>`,
    [
      [
        'Center hero',
        () => {
          close()
          world.center()
        },
      ],
      ['Castle', castle],
    ],
  )
}
function castle() {
  const here = game.at === 'home'
  const list = units.map(({ name, cost, power }, i) => {
    const price = cost.map((v, j) => (v ? goods[j] + v : '')).join('')
    return [
      `${sprite(i ? i + 6 : 0)} ${name} +${power} <span>${price}</span>`,
      () => {
        if (recruit(game, i)) update()
        castle()
      },
      !here || cost.some((n, j) => n > game.stock[j]),
    ]
  })
  if (!here) list.push(['Travel to castle', () => plan('home')])
  panel(
    'Highcourt',
    `<p>${here ? 'Recruit troops to increase army power.' : 'Visit your castle to recruit troops.'}</p><div class="costs">${$('#stock').innerHTML}</div>`,
    list,
  )
}
function spells() {
  const spells = [
    ['Haste', '+6 moves'],
    ['Ward', 'Half damage next battle'],
    ['Heal', 'Restore full health'],
  ]
  panel(
    'Spellbook',
    `<p>One spell per day • 2 crystals each</p><p>${game.stock[3]} crystals left${game.spell ? ' • Spell used today' : ''}${game.ward ? ' • Ward active' : ''}</p>`,
    spells.map(([name, effect]) => [
      name + ' <span>' + effect + '</span>',
      () => {
        cast(game, name.toLowerCase())
        cancel()
        update()
        close()
        notice(name + ' cast')
      },
      game.spell ||
        game.stock[3] < 2 ||
        (name === 'Ward' && game.ward) ||
        (name === 'Heal' && game.health === 100),
    ]),
  )
}
function quest() {
  panel(
    'The Black Keep',
    `<p>Defeat the dragon in the northeast keep by the end of day 14. Today is day ${game.day}.</p><p>Visit the mine and mill for daily income. The Star Tower grants five mages.</p><p>Choose a landmark, road or treasure, then press Move. Travel stops at guards and when your moves run low.</p><p>End Turn restores movement, heals 25 health and pays 250 gold plus income.</p>`,
    [
      ['Plan route to keep', () => plan('keep')],
      ['Close quest', close],
    ],
  )
}
function restart() {
  game = fresh()
  cancel()
  close()
  update(true)
  notice('Capture the Black Keep by day 14')
}
function result() {
  panel(
    game.result,
    `<p>${game.result === 'Victory' ? 'The Black Keep has fallen. Sir Aldric claims the crown!' : 'The Black Keep still stands.'}</p><p>Day ${game.day} • Level ${game.level} Knight</p>`,
    [['New campaign', restart]],
    true,
  )
}
function battle() {
  const b = game.battle
  const [, , name, enemy, hp] = places[game.at]
  const { heavy, damage } = intent(game)
  const incoming = Math.ceil(damage * (game.ward ? 0.5 : 1))
  function act(action) {
    fight(game, action)
    update()
    if (game.result) return result()
    if (game.battle) return battle()
    panel('Battle won', '<p>' + name + ' defeated!</p><p>+1 level • +600 gold • +3 ore</p>', [
      ['Continue', close],
    ])
  }
  panel(
    name,
    `<div class="fight">
    <div>${sprite(0)}<meter min="0" max="100" value="${game.health}"></meter>${game.health} / 100</div>
    <div>${sprite(enemy)}<meter min="0" max="${hp}" value="${b.hp}"></meter>${b.hp} / ${hp}</div></div>
    <p>${b.log}</p><p>Round ${b.round} • ${heavy ? 'Heavy strike' : 'Strike'} incoming for ${incoming}</p>`,
    [
      ['Attack <span>' + power(game) + ' damage</span>', () => act('attack')],
      ['Guard <span>' + Math.ceil(power(game) / 2) + ' damage • block 85%</span>', () => act('guard')],
      [
        'Arc bolt <span>' +
          (power(game) + game.army[2] * 12) +
          ' damage • 1 of ' +
          game.stock[3] +
          ' crystals</span>',
        () => act('bolt'),
        !game.stock[3],
      ],
    ],
    true,
  )
}
function menu() {
  panel('Game menu', '<p>Day ' + game.day + ' of 14 • ' + places[game.at][2] + '</p>', [
    ['Resume', close],
    ['How to play', quest],
    [
      'New campaign',
      () =>
        panel('Start over?', '<p>Your current campaign will be lost.</p>', [
          ['Keep playing', close],
          ['Start over', restart],
        ]),
    ],
  ])
}
async function start() {
  for (const el of document.querySelectorAll('[data-icon]')) el.innerHTML = icon(el.dataset.icon)
  world = await createWorld(select)
  $('#cancel').onclick = cancel
  $('#go').onclick = go
  $('#quest').onclick = quest
  $('#castle').onclick = castle
  $('#hero').onclick = hero
  $('#magic').onclick = spells
  $('#menu').onclick = menu
  $('#sound').onclick = () => {
    muted = !muted
    update()
    tone()
  }
  $('#army').onclick = (e) => {
    const id = e.target.closest('[data-unit]')?.dataset.unit
    if (id === undefined) return
    const u = units[id]
    panel(
      u.name,
      `<div class="bust">${sprite(+id ? +id + 6 : 0)}</div><p>${game.army[id]} troops • ${u.power * game.army[id]} army power</p><p>${id === '2' ? 'Each mage adds 12 damage to Arc bolt.' : 'Each recruit adds ' + u.power + ' damage to attacks.'}</p>`,
      [['Recruit at castle', castle]],
    )
  }
  $('#end').onclick = () => {
    cancel()
    endTurn(game)
    update()
    tone(360)
    if (game.result) result()
    else notice('Day ' + game.day + ' • Movement restored')
  }
  window.onkeydown = (e) => {
    if (dialog.open || busy) return
    if (e.key === 'Escape') cancel()
    if (e.key === 'Enter' && travel.length && document.activeElement === document.body) go()
  }
  document.addEventListener('visibilitychange', () => ($('#hint').hidden = true))
  update(true)
  if (game.result) result()
  else if (game.battle) battle()
  document.body.classList.add('ready')
}
start().catch((err) => {
  notice('Map unavailable. Check WebGL 2 and reload.')
  clearTimeout(timer)
  console.error(err)
})
