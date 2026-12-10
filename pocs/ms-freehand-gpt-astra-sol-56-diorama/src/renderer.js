(() => {
  const { random, terrain } = BrasilWorld;
  const palettes = {
    day: { grass: '#6a9251', leaves: '#41794a', light: '#83a256', mountain: '#6c8b64', stone: '#7e9180', sand: '#e7d29a', water: '#71b7af', deep: '#4d938b', walk: '#d8d4b6', paving: '#c1b69a', trunk: '#826d42', window: '#486a68', cloud: '#f5f4df' },
    sunset: { grass: '#8c9250', leaves: '#5b794a', light: '#b0aa66', mountain: '#87906b', stone: '#a49a7b', sand: '#f0c88f', water: '#91b6a6', deep: '#658e87', walk: '#dec5a3', paving: '#c5a783', trunk: '#8a6546', window: '#8b796a', cloud: '#f5dfb3' },
    night: { grass: '#3f6650', leaves: '#294f40', light: '#537c56', mountain: '#4a6860', stone: '#5a7471', sand: '#9d9d7b', water: '#3f777d', deep: '#31585f', walk: '#8e9a88', paving: '#74877c', trunk: '#5f6250', window: '#efca7b', cloud: '#718b87' }
  };
  function shade(hex, factor) {
    const n = parseInt(hex.slice(1), 16);
    return `rgb(${Math.round((n >> 16) * factor)},${Math.round(((n >> 8) & 255) * factor)},${Math.round((n & 255) * factor)})`;
  }
  class DioramaRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.state = { scene: 'rio', time: 'day', zoom: 1, panX: 0, panY: 0, motion: true };
      this.t = 0;
    }
    project(x, y, z = 0) {
      return [420 + (x - y) * 11, 103 + (x + y) * 5.5 - z * 5.5];
    }
    polygon(points, color) {
      this.ctx.fillStyle = color;
      this.ctx.beginPath();
      points.forEach(([x, y], i) => i ? this.ctx.lineTo(Math.round(x), Math.round(y)) : this.ctx.moveTo(Math.round(x), Math.round(y)));
      this.ctx.closePath();
      this.ctx.fill();
    }
    rect(x, y, w, h, color) {
      this.ctx.fillStyle = color;
      this.ctx.fillRect(Math.round(x), Math.round(y), Math.max(1, Math.round(w)), Math.max(1, Math.round(h)));
    }
    line(points, color, width = 1) {
      this.ctx.strokeStyle = color;
      this.ctx.lineWidth = width;
      this.ctx.beginPath();
      points.forEach(([x, y], i) => i ? this.ctx.lineTo(Math.round(x), Math.round(y)) : this.ctx.moveTo(Math.round(x), Math.round(y)));
      this.ctx.stroke();
    }
    box(x, y, z, w, d, h, color, sideColor) {
      const a = this.project(x, y, z + h), b = this.project(x + w, y, z + h), c = this.project(x + w, y + d, z + h), e = this.project(x, y + d, z + h);
      const ab = this.project(x, y, z), bb = this.project(x + w, y, z), cb = this.project(x + w, y + d, z), eb = this.project(x, y + d, z);
      this.polygon([a, e, eb, ab], shade(sideColor || color, .8));
      this.polygon([b, c, cb, bb], shade(sideColor || color, .67));
      this.polygon([e, c, cb, eb], shade(sideColor || color, .86));
      this.polygon([a, b, c, e], color);
    }
    tree(x, y, z, size = 1, palm = false) {
      const p = this.palette;
      const h = palm ? 6.2 * size : 4.5 * size;
      this.box(x, y, z, .26, .26, h, p.trunk);
      if (palm) {
        const [sx, sy] = this.project(x, y, z + h);
        const wind = Math.sin(this.t * .7 + x) * 1.4;
        for (let i = 0; i < 6; i++) {
          const angle = i * Math.PI / 3 + .25;
          const dx = Math.cos(angle) * 15 * size, dy = Math.sin(angle) * 8 * size;
          this.polygon([[sx, sy], [sx + dx * .65, sy + dy - 3 + wind], [sx + dx, sy + dy + 3], [sx + dx * .6, sy + dy]], i % 2 ? p.leaves : p.light);
        }
        this.rect(sx - 1, sy, 3, 2, p.trunk);
      } else {
        this.box(x - .65 * size, y - .65 * size, z + h - 2 * size, 1.6 * size, 1.6 * size, 1.6 * size, p.leaves);
        this.box(x - .4 * size, y - .4 * size, z + h - .6 * size, 1.1 * size, 1.1 * size, 1.3 * size, p.light);
        this.box(x - .12 * size, y - .12 * size, z + h + .6 * size, .55 * size, .55 * size, .55 * size, p.leaves);
      }
    }
    building(x, y, z, w, d, h, color, roof = 'flat') {
      const p = this.palette;
      this.box(x, y, z, w, d, h, color);
      this.box(x - .06, y - .06, z + h, w + .12, d + .12, .22, roof === 'tile' ? '#b9774f' : '#d6c9ad');
      const floors = Math.max(1, Math.floor(h / 1.25));
      for (let level = 0; level < floors; level++) {
        for (let j = .35; j < w; j += .63) {
          const [sx, sy] = this.project(x + j, y + d + .01, z + .6 + level * 1.25);
          this.rect(sx, sy, 3, 3, this.state.time === 'night' && random(j, level, x) > .35 ? '#f4cd75' : p.window);
          this.rect(sx + 1, sy, 1, 3, shade(color, .9));
        }
        for (let j = .35; j < d; j += .7) {
          const [sx, sy] = this.project(x + w + .01, y + j, z + .6 + level * 1.25);
          this.rect(sx, sy, 2, 3, p.window);
        }
      }
      if (roof === 'tile') {
        this.box(x + .15, y + .15, z + h + .2, w - .3, d - .3, .35, '#c58a61');
        for (let j = 0; j < w; j += .3) this.line([this.project(x + j, y, z + h + .6), this.project(x + j, y + d, z + h + .6)], '#a96f4b');
      } else if (h < 6 && random(x, y) > .55) this.box(x + .2, y + .2, z + h + .2, .5, .5, .5, '#7c9490');
    }
    person(x, y, z, color) {
      const [sx, sy] = this.project(x, y, z);
      this.rect(sx - 1, sy - 3, 1, 3, '#536154');
      this.rect(sx + 1, sy - 3, 1, 3, '#536154');
      this.rect(sx - 1, sy - 6, 3, 4, color);
      this.rect(sx, sy - 8, 2, 2, '#c79b75');
    }
    umbrella(x, y, z, color) {
      const [sx, sy] = this.project(x, y, z);
      this.rect(sx, sy - 7, 1, 8, '#9b8a59');
      this.polygon([[sx - 7, sy - 7], [sx - 4, sy - 11], [sx + 2, sy - 12], [sx + 7, sy - 8], [sx + 6, sy - 6], [sx, sy - 7]], color);
      this.polygon([[sx, sy - 12], [sx + 2, sy - 7], [sx - 4, sy - 7]], '#f5e6b5');
      this.rect(sx + 5, sy + 2, 6, 2, '#f0dfb5');
    }
    boat(x, y, type = 'sail') {
      const p = this.palette;
      const [sx, sy] = this.project(x, y, .3);
      this.line([[sx - 12, sy + 5], [sx - 3, sy + 8], [sx + 10, sy + 3]], '#b8d0b9');
      this.polygon([[sx - 10, sy], [sx + 12, sy], [sx + 7, sy + 5], [sx - 6, sy + 5]], type === 'sail' ? '#d2b77b' : '#a8784c');
      this.rect(sx - 1, sy - 21, 1, 22, '#8c8265');
      if (type === 'sail') {
        this.polygon([[sx - 2, sy - 21], [sx - 2, sy - 2], [sx - 13, sy - 2]], p.cloud);
        this.polygon([[sx + 1, sy - 17], [sx + 1, sy - 3], [sx + 11, sy - 3]], '#e6d7ab');
      } else {
        this.box(x - .6, y - .25, .5, 1.5, .9, 1, '#e4bd6e');
        this.box(x - .7, y - .4, 1.6, 1.7, 1.1, .2, '#bc7648');
      }
    }
    cloud(x, y, scale = 1) {
      const c = this.palette.cloud;
      this.rect(x, y, 27 * scale, 4 * scale, c);
      this.rect(x + 5 * scale, y - 4 * scale, 18 * scale, 5 * scale, c);
      this.rect(x + 9 * scale, y - 7 * scale, 9 * scale, 4 * scale, c);
      this.rect(x - 5 * scale, y + 2 * scale, 36 * scale, 2 * scale, c);
    }
    drawGround() {
      const id = this.state.scene, p = this.palette;
      for (let depth = 0; depth < 55; depth++) {
        for (let x = 0; x < 28; x++) {
          const y = depth - x;
          if (y < 0 || y >= 28 || (x === 0 && y === 0) || (x === 27 && y === 27)) continue;
          const cell = terrain(id, x, y), r = random(x, y);
          let color = p[cell.kind];
          if (cell.kind === 'mountain') color = r > .65 ? p.stone : p.mountain;
          if (cell.kind === 'grass') color = r > .7 ? p.light : p.grass;
          if (cell.kind === 'walk') color = (x + Math.floor(Math.sin(y * 1.4) * 1.7)) % 3 === 0 ? '#6c796a' : p.walk;
          const side = cell.kind === 'water' ? p.deep : cell.kind === 'mountain' ? p.mountain : cell.kind === 'sand' ? '#baac78' : '#9b9269';
          this.box(x, y, -4, 1, 1, 4 + cell.height, color, side);
          const [sx, sy] = this.project(x + .5, y + .5, cell.height);
          if (cell.kind === 'water') {
            if (r > .67) {
              const wave = Math.sin(this.t * 1.6 + x + y * 3);
              this.rect(sx - 3, sy + wave, 5 + r * 6, 1, r > .85 ? '#b3d4c1' : shade(p.water, 1.1));
            }
          } else if (cell.kind === 'sand' && r > .45) this.rect(sx, sy, 2, 1, '#c5b47e');
          else if (cell.kind === 'mountain' && r > .6) this.rect(sx - 2, sy, 4, 1, shade(color, 1.12));
          if (x === 27 || y === 27) {
            const [bx, by] = this.project(x, y, -2.5);
            this.rect(bx, by, 2, 1, shade(side, 1.1));
          }
        }
      }
    }
    rioObjects() {
      const objects = [], p = this.palette;
      const colors = ['#d9946d', '#e2bd62', '#75aaa1', '#c9755d', '#e0c89b', '#7fa5b4', '#ecc982', '#cd9297'];
      for (let x = 1; x < 25; x += 1.5) for (let y = 1; y < 24; y += 1.6) {
        const cell = terrain('rio', x, y);
        if (cell.kind === 'grass' && x + y < 22 && !(x > 8 && y > 4) && random(x, y) > .24) objects.push({ depth: x + y, draw: () => this.tree(x, y, cell.height, .7 + random(x, y) * .4) });
      }
      for (let x = 9; x < 21; x += 1.7) for (let y = 5; y < 17; y += 1.7) {
        if (x + y > 28 || x + y < 17 || (x > 18 && y < 9)) continue;
        const z = terrain('rio', x, y).height;
        const h = 2 + Math.floor(random(x, y) * 4);
        objects.push({ depth: x + y + 1, draw: () => this.building(x, y, z, 1.4, 1.35, h, colors[Math.floor(random(x, y, 3) * colors.length)], 'tile') });
      }
      for (let x = 8; x <= 24; x += 2.2) {
        const y = 29 - x;
        if (y > 19 || y < 4) continue;
        objects.push({ depth: x + y + 1, draw: () => this.building(x, y - 1.3, 2, 1.65, 1.3, 5 + random(x, y) * 4, '#ded8b7') });
      }
      objects.push({ depth: 17, draw: () => {
        const z = terrain('rio', 6, 10).height;
        this.box(6.1, 10.1, z, .8, .8, 1.3, '#cccdb4');
        const [sx, sy] = this.project(6.5, 10.5, z + 1.2);
        this.polygon([[sx - 4, sy], [sx + 4, sy], [sx + 3, sy - 20], [sx - 3, sy - 20]], '#dedfc9');
        this.rect(sx - 16, sy - 21, 32, 4, '#e9e6cf');
        this.rect(sx - 2, sy - 29, 5, 6, '#ece9d4');
        this.rect(sx + 3, sy - 18, 1, 17, '#b3bdac');
      }});
      objects.push({ depth: 29, draw: () => {
        const a = this.project(22, 5, 15.5), b = this.project(25, 3, 7);
        this.line([a, [a[0] + 25, a[1] + 8], b], '#6d7c66');
        const t = .5 + Math.sin(this.t * .18) * .35;
        const sx = a[0] + (b[0] - a[0]) * t, sy = a[1] + (b[1] - a[1]) * t;
        this.rect(sx, sy, 1, 4, '#697962');
        this.rect(sx - 4, sy + 4, 9, 7, '#dbc16c');
        this.rect(sx - 3, sy + 5, 7, 3, '#507471');
      }});
      for (let x = 6; x < 25; x += 2.6) {
        const y = 31 - x;
        if (y > 25 || y < 5) continue;
        objects.push({ depth: x + y, draw: () => this.tree(x, y, 1, .85, true) });
      }
      for (let i = 0; i < 13; i++) {
        const x = 9 + random(i, 2) * 17, y = 33 - x + random(i, 4);
        objects.push({ depth: x + y, draw: () => this.umbrella(x, y, 1, ['#c88161', '#6daba1', '#e2bf68'][i % 3]) });
      }
      for (let i = 0; i < 28; i++) {
        const x = 6 + random(i, 5) * 19, y = 30.2 - x + random(i, 7) * 2.8;
        if (y < 4 || y > 25) continue;
        objects.push({ depth: x + y, draw: () => this.person(x + Math.sin(this.t * .3 + i) * .07, y, 1.1, colors[i % colors.length]) });
      }
      return objects;
    }
    amazonObjects() {
      const objects = [];
      for (let x = 1; x < 27; x += 1.8) for (let y = 1; y < 27; y += 1.9) {
        const cell = terrain('amazon', x, y);
        if (cell.kind !== 'water' && !(x > 18 && x < 24 && y > 5 && y < 13) && random(x, y) > .13) objects.push({ depth: x + y, draw: () => this.tree(x, y, cell.height, 1.2 + random(x, y) * .7, random(x, y) > .88) });
      }
      for (let i = 0; i < 4; i++) {
        const x = 19 + i * .75, y = 5 + i * 2.4;
        objects.push({ depth: x + y, draw: () => {
          for (const dx of [0, 1.7]) for (const dy of [0, 1.7]) this.box(x + dx, y + dy, 0, .18, .18, 4, '#8a7352');
          this.building(x, y, 4, 2, 2, 2.8, ['#d3b271', '#a3b58c', '#c69063', '#c6bb85'][i], 'tile');
          this.box(x - 2, y + 1.5, 1.5, 2, .7, .2, '#a88d5c');
        }});
      }
      objects.push({ depth: 32, draw: () => this.boat(14.5 + Math.sin(this.t * .1), 17, 'river') });
      return objects;
    }
    salvadorObjects() {
      const objects = [], colors = ['#daa46b', '#92b7ba', '#cf8b85', '#e0cd8d', '#a3b58c', '#bda8b0'];
      for (let x = 3; x < 24; x += 2.6) for (let y = 3; y < 24; y += 3.6) {
        if (x + y > 29 || (x > 16 && y < 11) || (x > 7 && x < 14 && y > 9 && y < 16)) continue;
        const z = terrain('salvador', x, y).height;
        objects.push({ depth: x + y, draw: () => {
          const h = 4 + Math.floor(random(x, y) * 3);
          this.building(x, y, z, 2.1, 2, h, colors[Math.floor(random(x, y) * 6)], 'tile');
          this.box(x - .05, y + 1.95, z, 2.2, .18, .4, '#e9d7b0');
          for (let j = .4; j < 2; j += .8) {
            const [sx, sy] = this.project(x + j, y + 2.05, z + h - .7);
            this.rect(sx - 1, sy, 5, 1, '#efdfbe');
            this.rect(sx - 1, sy + 3, 5, 1, '#efdfbe');
          }
        }});
      }
      objects.push({ depth: 27, draw: () => {
        const x = 18, y = 5, z = terrain('salvador', 18, 5).height;
        this.building(x, y, z, 3.3, 3.5, 6, '#9db6bd', 'tile');
        for (const tx of [18, 20.6]) {
          this.building(tx, y + 2.6, z, .8, .9, 11, '#a6c0c1');
          this.box(tx + .2, y + 2.8, z + 11, .4, .5, .8, '#dfd4ad');
          const [sx, sy] = this.project(tx + .4, y + 3, z + 12.2);
          this.rect(sx, sy - 5, 1, 6, '#d5ba73'); this.rect(sx - 2, sy - 3, 5, 1, '#d5ba73');
        }
      }});
      objects.push({ depth: 24, draw: () => {
        this.box(10, 12, 4, .7, .7, 3.5, '#bbbd9f');
        this.box(9.6, 11.6, 4, 1.5, 1.5, .4, '#d3c9a5');
        this.box(9.8, 11.8, 7.5, 1.1, 1.1, .4, '#e1d4ac');
      }});
      for (let i = 0; i < 23; i++) {
        const x = 4 + random(i, 8) * 20, y = 31 - x;
        objects.push({ depth: x + y, draw: () => this.person(x, y, terrain('salvador', x, y).height, colors[i % 6]) });
      }
      for (let x = 6; x < 26; x += 4) objects.push({ depth: 33, draw: () => this.tree(x, 32 - x, 3, 1, true) });
      return objects;
    }
    draw(time = 0) {
      this.t = time;
      const { ctx, canvas, state } = this;
      this.palette = palettes[state.time];
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.save();
      ctx.scale(canvas.width / 840, canvas.height / 500);
      ctx.translate(420 + state.panX, 260 + state.panY);
      ctx.scale(state.zoom, state.zoom);
      ctx.translate(-420, -260);
      ctx.save();
      ctx.translate(420, 420); ctx.scale(1, .37);
      const shadow = ctx.createRadialGradient(0, 0, 70, 0, 0, 310);
      shadow.addColorStop(0, '#273f3538'); shadow.addColorStop(1, '#273f3500');
      ctx.fillStyle = shadow; ctx.fillRect(-330, -330, 660, 660); ctx.restore();
      if (state.time === 'night') {
        for (let i = 0; i < 35; i++) {
          const x = 100 + random(i, 0) * 640, y = 52 + random(i, 1) * 120;
          this.rect(x, y, i % 8 === 0 ? 2 : 1, 1, '#c6cfad');
        }
        this.rect(671, 91, 12, 12, '#e1d8a4'); this.rect(675, 88, 10, 12, '#283e43');
      } else {
        this.cloud(216 + Math.sin(time * .08) * 10, 101, 1.1);
        this.cloud(612 + Math.sin(time * .09) * 8, 124, .8);
        this.cloud(530 + Math.sin(time * .07) * 8, 70, .55);
      }
      this.drawGround();
      const objects = state.scene === 'rio' ? this.rioObjects() : state.scene === 'amazon' ? this.amazonObjects() : this.salvadorObjects();
      objects.sort((a, b) => a.depth - b.depth);
      objects.forEach(object => object.draw());
      if (state.scene !== 'amazon') {
        this.boat(23.5 + Math.sin(time * .13) * .7, 21.5);
        this.boat(14.5, 26 + Math.sin(time * .1) * .5);
      }
      if (state.time !== 'night') for (let i = 0; i < 5; i++) {
        const x = 320 + i * 45 + Math.sin(time * .2 + i) * 14, y = 91 + i % 3 * 19;
        const wing = Math.sin(time * 3 + i) * 2;
        this.line([[x - 3, y + wing], [x, y + 2], [x + 3, y + wing]], '#728674');
      }
      if (state.time === 'night' && state.scene === 'amazon') for (let i = 0; i < 20; i++) {
        const x = 200 + random(i, 9) * 440, y = 170 + random(i, 10) * 170;
        if (Math.sin(time + i) > .1) this.rect(x + Math.sin(time + i) * 3, y, 1, 1, '#e9da87');
      }
      ctx.restore();
    }
    landmarkPosition(landmark) {
      let [x, y] = this.project(landmark.x, landmark.y, landmark.z);
      x = 420 + (x - 420) * this.state.zoom + this.state.panX;
      y = 260 + (y - 260) * this.state.zoom + this.state.panY - 19;
      const bounds = this.canvas.getBoundingClientRect();
      const scale = Math.min(bounds.width / 840, bounds.height / 500);
      return { x: (bounds.width - 840 * scale) / 2 + x * scale, y: (bounds.height - 500 * scale) / 2 + y * scale };
    }
  }
  globalThis.DioramaRenderer = DioramaRenderer;
})();
