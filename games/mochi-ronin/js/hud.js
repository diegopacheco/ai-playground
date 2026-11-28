import { SWORDS, ARMORS, xpToNext } from './rules.js';

const el = id => document.getElementById(id);
let last = '';

export function showScreen(name) {
  for (const screen of document.querySelectorAll('.screen')) screen.hidden = screen.id !== name;
  document.body.dataset.screen = name || 'play';
}

export function refresh(player, wave, left, countdown) {
  const status = left > 0 ? left + ' left' : countdown > 0 ? 'Next in ' + Math.ceil(countdown) : 'Clear!';
  const key = [player.hp, player.maxHp, player.xp, player.level, player.power, player.sword, player.armor, wave, status].join();
  if (key === last) return;
  last = key;
  el('hp-fill').style.width = (player.hp / player.maxHp) * 100 + '%';
  el('hp-text').textContent = player.hp + ' / ' + player.maxHp;
  el('xp-fill').style.width = (player.xp / xpToNext(player.level)) * 100 + '%';
  el('xp-text').textContent = player.xp + ' / ' + xpToNext(player.level) + ' XP';
  el('level').textContent = player.level;
  el('sword').textContent = SWORDS[player.sword].name;
  el('atk').textContent = 'ATK ' + (player.power + SWORDS[player.sword].atk);
  el('armor').textContent = ARMORS[player.armor].name;
  el('def').textContent = 'DEF ' + ARMORS[player.armor].def;
  el('wave').textContent = 'Wave ' + wave;
  el('left').textContent = status;
}

export function banner(title, detail, kind = '') {
  const box = el('banner');
  el('banner-title').textContent = title;
  el('banner-detail').textContent = detail;
  box.className = kind;
  void box.offsetWidth;
  box.classList.add('show');
}

export function loading(ratio) {
  el('start').textContent = ratio < 1 ? 'Loading ' + Math.round(ratio * 100) + '%' : 'Start Adventure';
  el('start').disabled = ratio < 1;
}

export function summary(id, player, wave) {
  el(id).textContent = 'Level ' + player.level + '  ·  Wave ' + wave + '  ·  ' + player.kills + ' defeated  ·  '
    + SWORDS[player.sword].name + '  ·  ' + ARMORS[player.armor].name;
}

export function pointer(angle) {
  const arrow = el('arrow');
  arrow.hidden = angle === null;
  if (angle !== null) arrow.style.transform = 'rotate(' + angle + 'rad) translateY(calc(var(--orbit, 130px) * -1))';
}

export function bossBar(ratio) {
  el('boss').hidden = ratio === null;
  if (ratio !== null) el('boss-fill').style.width = Math.max(0, ratio) * 100 + '%';
}
