export const resources = ['Gold', 'Wood', 'Ore', 'Crystals']
export const units = [
  { name: 'Knights', cost: [250, 0, 2, 0], power: 3 },
  { name: 'Archers', cost: [150, 2, 0, 0], power: 2 },
  { name: 'Mages', cost: [400, 0, 0, 2], power: 5 },
]
export const places = {
  home: [375, 455, 'Highcourt'],
  west: [417, 517, 'West Fork'],
  start: [547, 510, 'King’s Road'],
  fork: [656, 518, 'Crossroads'],
  north: [711, 453, 'North Fork'],
  gold: [762, 375, 'Treasure', 3],
  hill: [723, 270, 'Hill Road'],
  mine: [747, 199, 'Gold Mine'],
  grove: [490, 190, 'Timber', 4],
  mill: [254, 772, 'Windmill'],
  bend: [336, 651, 'Mill Road'],
  field: [355, 793, 'Low Fields'],
  wood: [520, 688, 'Timber', 4],
  south: [541, 796, 'South Fork'],
  camp: [559, 938, 'Orc Camp', 2, 140],
  ford: [739, 657, 'River Road'],
  gem: [898, 570, 'Crystals', 5],
  hoard: [828, 785, 'Treasure', 3],
  bank: [1069, 648, 'South Bank'],
  watch: [1257, 588, 'Orc Patrol', 2, 180],
  tower: [1383, 885, 'Star Tower'],
  east: [914, 427, 'East Road'],
  dragon: [1060, 379, 'Emerald Drake', 1, 300],
  bridge: [1190, 373, 'High Bridge'],
  cache: [1328, 423, 'Crystals', 5],
  keep: [1377, 239, 'Black Keep', 1, 620],
}
const roads = [
  ['home', 'west'],
  ['west', 'start'],
  ['start', 'fork'],
  ['fork', 'north'],
  ['north', 'gold', [703, 420]],
  ['gold', 'hill', [720, 330]],
  ['hill', 'mine', [768, 222]],
  ['hill', 'grove', [651, 249], [574, 243], [505, 213]],
  ['west', 'bend', [425, 579], [384, 610]],
  ['bend', 'field', [328, 707], [368, 746]],
  ['field', 'mill'],
  ['field', 'south'],
  ['south', 'camp', [547, 850], [584, 896]],
  ['south', 'ford', [628, 743], [693, 723]],
  ['south', 'wood'],
  ['start', 'wood'],
  ['fork', 'ford', [689, 555], [688, 606]],
  ['ford', 'gem'],
  ['ford', 'hoard'],
  ['ford', 'bank', [809, 653], [879, 676], [997, 635]],
  ['bank', 'watch', [1127, 631]],
  ['watch', 'tower', [1309, 576], [1371, 628], [1342, 726], [1340, 783], [1280, 832], [1303, 868]],
  ['watch', 'cache', [1349, 567], [1367, 520]],
  ['cache', 'bridge', [1267, 424]],
  ['north', 'east', [841, 418]],
  ['east', 'dragon', [952, 418], [1000, 382]],
  ['dragon', 'bridge'],
  ['bridge', 'keep', [1262, 354], [1298, 297], [1352, 277]],
]
export const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1])
const links = Object.fromEntries(Object.keys(places).map((id) => [id, []]))
for (const [a, b, ...via] of roads) {
  const cost = Math.ceil(distance(places[a], places[b]) / 105)
  links[a].push({ id: b, cost, via })
  links[b].push({ id: a, cost, via: [...via].reverse() })
}
export function fresh() {
  return {
    day: 1,
    move: 12,
    at: 'start',
    stock: [2500, 12, 8, 4],
    army: [12, 8, 3],
    claimed: [],
    level: 1,
    health: 100,
    spell: false,
    ward: false,
    battle: null,
    result: null,
  }
}
export function route(game, target) {
  const queue = [{ id: game.at, cost: 0, path: [] }]
  const seen = new Set()
  while (queue.length) {
    queue.sort((a, b) => a.cost - b.cost)
    const step = queue.shift()
    if (seen.has(step.id)) continue
    seen.add(step.id)
    if (step.id === target) {
      const travel = []
      for (const next of step.path) {
        if (next.cost > game.move) break
        travel.push(next)
        if (places[next.id][4] && !game.claimed.includes(next.id)) break
      }
      return travel
    }
    for (const link of links[step.id]) {
      const next = { ...link, cost: step.cost + link.cost }
      queue.push({ ...next, path: [...step.path, next] })
    }
  }
}
export function pay(game, cost) {
  if (cost.some((n, i) => game.stock[i] < n)) return false
  game.stock = game.stock.map((v, i) => v - cost[i])
  return true
}
export function recruit(game, i) {
  if (game.at !== 'home' || !pay(game, units[i].cost)) return false
  game.army[i]++
  return true
}
export const power = (g) => g.army.reduce((sum, n, i) => sum + n * units[i].power, g.level * 4)
export function arrive(g, step) {
  g.at = step.id
  g.move -= step.cost
  const [, , name, icon, hp] = places[g.at]
  if (g.claimed.includes(g.at)) return name
  if (hp) {
    g.battle = { hp, round: 1, log: 'Choose your first action.' }
    return name
  }
  if (icon === undefined && !['mine', 'mill', 'tower'].includes(g.at)) return name
  g.claimed.push(g.at)
  if (icon === 3) {
    g.stock[0] += 800
    return '+800 gold'
  }
  if (icon === 4) {
    g.stock[1] += 6
    return '+6 wood'
  }
  if (icon === 5) {
    g.stock[3] += 4
    return '+4 crystals'
  }
  if (g.at === 'tower') {
    g.army[2] += 5
    return 'Star Tower joined • +5 mages'
  }
  return g.at === 'mill'
    ? 'Windmill secured • +3 wood per day'
    : 'Mine secured • +300 gold and 2 ore per day'
}
export function endTurn(g) {
  if (g.battle || g.result) return
  if (g.day === 14) {
    g.result = 'Time ran out'
    return
  }
  g.day++
  g.move = 12
  g.spell = false
  g.health = Math.min(100, g.health + 25)
  g.stock[0] += 250
  if (g.claimed.includes('mine')) {
    g.stock[0] += 300
    g.stock[2] += 2
  }
  if (g.claimed.includes('mill')) g.stock[1] += 3
}
export function cast(g, spell) {
  if (g.spell || (spell === 'ward' && g.ward) || !pay(g, [0, 0, 0, 2])) return false
  if (spell === 'haste') g.move += 6
  if (spell === 'ward') g.ward = true
  if (spell === 'heal') g.health = 100
  g.spell = true
  return true
}
export function intent(g) {
  const heavy = g.battle.round % 3 === 2
  const base = g.at === 'keep' ? 22 : g.at === 'dragon' ? 16 : 10
  return { heavy, damage: base * (heavy ? 3 : 1) }
}
export function fight(g, action) {
  const b = g.battle
  if (!b || g.result) return
  const { damage } = intent(g)
  if (action === 'bolt' && !pay(g, [0, 0, 0, 1])) return
  const hit = power(g) + (action === 'bolt' ? g.army[2] * 12 : 0)
  const dealt = action === 'guard' ? Math.ceil(hit / 2) : hit
  b.hp -= dealt
  if (b.hp <= 0) {
    g.claimed.push(g.at)
    g.level++
    g.stock[0] += 600
    g.stock[2] += 3
    g.battle = null
    g.ward = false
    if (g.at === 'keep') g.result = 'Victory'
    return
  }
  const taken = Math.ceil(damage * (action === 'guard' ? 0.15 : 1) * (g.ward ? 0.5 : 1))
  g.health = Math.max(0, g.health - taken)
  b.log = 'You dealt ' + dealt + ' damage and took ' + taken + '.'
  b.round++
  if (!g.health) g.result = 'Defeat'
}
