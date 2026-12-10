(() => {
  const scenes = Object.freeze({
    rio: { id: 'rio', number: '01', title: 'Rio de Janeiro', subtitle: 'THE MARVELOUS CITY', coordinates: '22°54′ S · 43°12′ W', landmarks: [
      { name: 'Cristo Redentor', x: 6.5, y: 10.5, z: 26, text: 'Arms open to the city. Christ the Redeemer stands atop Corcovado, 710 meters above Rio, watching over mountains, neighborhoods and the sea.', note: 'CORCOVADO · RIO DE JANEIRO' },
      { name: 'Pão de Açúcar', x: 22, y: 5, z: 18, text: 'A granite peak rising from Guanabara Bay. The Sugarloaf cable cars have carried travelers above the water since 1912.', note: 'URCA · RIO DE JANEIRO' },
      { name: 'Copacabana', x: 20.5, y: 15, z: 2, text: 'Four kilometers of sand, sea and everyday life. The black-and-white waves of its famous Portuguese-stone promenade echo the ocean beside it.', note: 'ZONA SUL · RIO DE JANEIRO' }
    ]},
    amazon: { id: 'amazon', number: '02', title: 'Amazônia', subtitle: 'THE FOREST THAT BREATHES', coordinates: '03°07′ S · 60°01′ W', landmarks: [
      { name: 'The living canopy', x: 6, y: 10, z: 17, text: 'Layers of green, from the forest floor to the sunlit canopy. The Amazon rainforest is home to an extraordinary variety of plants and animals.', note: 'AMAZON RAINFOREST' },
      { name: 'Riverside life', x: 20, y: 8, z: 8, text: 'Homes raised on wooden stilts follow the rhythm of the river. For many riverside communities, the water is a road, a pantry and a gathering place.', note: 'RIBEIRINHO COMMUNITIES' },
      { name: 'Rio Negro', x: 18, y: 20, z: 1, text: 'Dark, reflective waters wind through the forest. Near Manaus, the Rio Negro meets the sandy-colored Solimões to form the Amazon River.', note: 'AMAZONAS · BRAZIL' }
    ]},
    salvador: { id: 'salvador', number: '03', title: 'Salvador', subtitle: 'A CITY WITH A SOUL', coordinates: '12°58′ S · 38°30′ W', landmarks: [
      { name: 'Pelourinho', x: 9, y: 11, z: 10, text: 'Pastel façades, cobbled streets and music around the corner. Salvador’s historic center holds centuries of Afro-Brazilian culture and living tradition.', note: 'HISTORIC CENTER · SALVADOR' },
      { name: 'Igreja do Rosário', x: 19, y: 6, z: 15, text: 'The blue church of Our Lady of the Rosary of the Black People stands in Pelourinho. Built by a Black brotherhood, it remains a place of faith and cultural memory.', note: 'LARGO DO PELOURINHO' },
      { name: 'Baía de Todos-os-Santos', x: 19, y: 21, z: 1, text: 'A wide blue bay named All Saints. Boats, islands and the sea breeze have shaped Salvador since its earliest days.', note: 'BAHIA · BRAZIL' }
    ]}
  });
  function random(x, y, seed = 0) {
    const n = Math.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453;
    return n - Math.floor(n);
  }
  function terrain(id, x, y) {
    if (id === 'amazon') {
      const river = x > 10 + Math.sin(y * .21) * 3 && x < 19 + Math.sin(y * .21) * 3;
      return { kind: river ? 'water' : 'grass', height: river ? 0 : 2 + Math.floor(random(x, y) * 2) };
    }
    if (id === 'salvador') {
      if (x + y > 35) return { kind: 'water', height: 0 };
      return { kind: x + y > 32 ? 'sand' : 'paving', height: x + y > 32 ? 1 : 3 + Math.max(0, Math.floor((24 - x - y) / 7)) };
    }
    const coast = x + y + Math.sin(x * .32) * 1.5;
    if (coast > 35 || x > 26) return { kind: 'water', height: 0 };
    if (coast > 31.2) return { kind: 'sand', height: 1 };
    if (coast > 29.1) return { kind: 'walk', height: 1 };
    const corcovado = Math.max(0, 17 - Math.hypot((x - 6) * 1.12, y - 10) * 3.2);
    const sugarloaf = Math.max(0, 13 - Math.hypot((x - 22) * 1.2, y - 5) * 4.5);
    const hill = Math.max(corcovado, sugarloaf);
    return { kind: hill > 4 ? 'mountain' : 'grass', height: 2 + Math.floor(hill) };
  }
  function clampZoom(zoom) { return Math.min(1.6, Math.max(.7, Math.round(zoom * 10) / 10)); }
  globalThis.BrasilWorld = Object.freeze({ scenes, random, terrain, clampZoom });
})();
