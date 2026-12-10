(() => {
  const { scenes, clampZoom } = BrasilWorld;
  const canvas = document.querySelector('#diorama');
  const viewer = document.querySelector('.viewer');
  const renderer = new DioramaRenderer(canvas);
  const state = renderer.state;
  const layer = document.querySelector('#landmarks');
  const dialog = document.querySelector('#info-dialog');
  let labelsVisible = true;
  let elapsed = 0;
  let lastFrame = 0;
  let previousTimestamp = 0;
  let drag = null;
  let toastTimer;
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  state.motion = !reducedMotion.matches;

  function positionLabels() {
    layer.querySelectorAll('button').forEach((button, i) => {
      const position = renderer.landmarkPosition(scenes[state.scene].landmarks[i]);
      button.style.left = `${position.x}px`;
      button.style.top = `${position.y}px`;
      button.hidden = !labelsVisible || position.x < 40 || position.y < 25 || position.x > viewer.clientWidth - 40 || position.y > viewer.clientHeight - 105;
    });
  }
  function render() {
    renderer.draw(elapsed);
    positionLabels();
    document.querySelector('#zoom-label').textContent = `${Math.round(state.zoom * 100)}%`;
    document.querySelector('#zoom-out').disabled = state.zoom <= .7;
    document.querySelector('#zoom-in').disabled = state.zoom >= 1.6;
  }
  function showInfo(title, text, note, eyebrow = 'A CLOSER LOOK') {
    document.querySelector('#dialog-title').textContent = title;
    document.querySelector('#dialog-description').textContent = text;
    document.querySelector('#dialog-foot').textContent = note;
    document.querySelector('#dialog-eyebrow').textContent = eyebrow;
    dialog.showModal();
  }
  function chooseScene(id) {
    if (!Object.hasOwn(scenes, id)) return;
    state.scene = id;
    state.panX = 0;
    state.panY = 0;
    state.zoom = 1;
    const scene = scenes[id];
    document.querySelector('#scene-title').textContent = scene.title;
    document.querySelector('#scene-subtitle').textContent = scene.subtitle;
    document.querySelector('#scene-number').textContent = `${scene.number} / 03`;
    document.querySelector('#coordinates').textContent = scene.coordinates;
    canvas.setAttribute('aria-label', `Pixel-art ${scene.title}: ${scene.landmarks.map(item => item.name).join(', ')}. Drag to move, use plus and minus to zoom.`);
    document.querySelectorAll('[data-scene]').forEach(button => {
      const active = button.dataset.scene === id;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    layer.replaceChildren();
    scene.landmarks.forEach(landmark => {
      const button = document.createElement('button');
      button.className = 'landmark';
      button.textContent = landmark.name;
      button.addEventListener('click', () => showInfo(landmark.name, landmark.text, landmark.note));
      layer.append(button);
    });
    render();
  }
  function setZoom(zoom) {
    state.zoom = clampZoom(zoom);
    render();
  }
  function updateMotion() {
    const button = document.querySelector('#toggle-motion');
    button.setAttribute('aria-pressed', String(!state.motion));
    button.setAttribute('aria-label', state.motion ? 'Pause animation' : 'Play animation');
    button.title = state.motion ? 'Pause animation' : 'Play animation';
    button.innerHTML = state.motion ? '<svg viewBox="0 0 24 24"><path d="M9 6v12M15 6v12"/></svg>' : '<svg viewBox="0 0 24 24"><path d="m8 5 11 7-11 7Z"/></svg>';
    document.querySelector('#scene-status').textContent = state.motion ? 'A living little postcard' : 'A little moment, held still';
  }
  document.querySelectorAll('[data-scene]').forEach(button => button.addEventListener('click', () => chooseScene(button.dataset.scene)));
  document.querySelectorAll('[data-time]').forEach(button => button.addEventListener('click', () => {
    state.time = button.dataset.time;
    viewer.dataset.time = state.time;
    const weather = { day: ['☀', 'A little afternoon sunshine'], sunset: ['◒', 'Everything turns to gold'], night: ['☾', 'Under a Brazilian moon'] }[state.time];
    document.querySelector('#weather-icon').textContent = weather[0];
    document.querySelector('#weather-label').textContent = weather[1];
    document.querySelectorAll('[data-time]').forEach(item => {
      const active = item === button;
      item.classList.toggle('active', active);
      item.setAttribute('aria-pressed', String(active));
    });
    render();
  }));
  document.querySelector('#zoom-in').addEventListener('click', () => setZoom(state.zoom + .1));
  document.querySelector('#zoom-out').addEventListener('click', () => setZoom(state.zoom - .1));
  document.querySelector('#reset-view').addEventListener('click', () => { state.panX = 0; state.panY = 0; state.zoom = 1; render(); });
  document.querySelector('#toggle-labels').addEventListener('click', event => {
    labelsVisible = !labelsVisible;
    event.currentTarget.setAttribute('aria-pressed', String(labelsVisible));
    event.currentTarget.setAttribute('aria-label', labelsVisible ? 'Hide landmarks' : 'Show landmarks');
    positionLabels();
  });
  document.querySelector('#toggle-motion').addEventListener('click', () => { state.motion = !state.motion; updateMotion(); });
  reducedMotion.addEventListener('change', event => { state.motion = !event.matches; updateMotion(); });
  document.querySelector('#save-postcard').addEventListener('click', () => {
    const postcard = document.createElement('canvas');
    postcard.width = 1680; postcard.height = 1120;
    const ctx = postcard.getContext('2d');
    ctx.fillStyle = { day: '#e4e9db', sunset: '#e9dfcc', night: '#283e43' }[state.time];
    ctx.fillRect(0, 0, 1680, 1120);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(canvas, 0, 60, 1680, 1000);
    ctx.fillStyle = state.time === 'night' ? '#e0e3c7' : '#254d40';
    ctx.font = '36px Georgia'; ctx.fillText(scenes[state.scene].title, 65, 80);
    ctx.font = '16px monospace'; ctx.fillText('BRASIL EM MINIATURA / THE PIXEL POSTCARD COLLECTION', 65, 1070);
    const link = document.createElement('a');
    link.download = `brasil-${state.scene}-${state.time}.png`;
    link.href = postcard.toDataURL('image/png');
    link.click();
    const toast = document.querySelector('#toast');
    toast.textContent = 'Your little piece of Brazil, saved.';
    toast.classList.add('visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove('visible'), 3000);
  });
  canvas.addEventListener('pointerdown', event => {
    drag = { x: event.clientX, y: event.clientY, panX: state.panX, panY: state.panY };
    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add('dragging');
  });
  canvas.addEventListener('pointermove', event => {
    if (!drag) return;
    const bounds = canvas.getBoundingClientRect();
    const scale = Math.min(bounds.width / 840, bounds.height / 500);
    state.panX = Math.max(-130, Math.min(130, drag.panX + (event.clientX - drag.x) / scale));
    state.panY = Math.max(-65, Math.min(65, drag.panY + (event.clientY - drag.y) / scale));
    render();
  });
  function endDrag() { drag = null; canvas.classList.remove('dragging'); }
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
  canvas.addEventListener('lostpointercapture', endDrag);
  canvas.addEventListener('wheel', event => { event.preventDefault(); setZoom(state.zoom + (event.deltaY < 0 ? .1 : -.1)); }, { passive: false });
  canvas.addEventListener('keydown', event => {
    if (event.key === '+' || event.key === '=') setZoom(state.zoom + .1);
    else if (event.key === '-') setZoom(state.zoom - .1);
    else if (event.key === 'Home' || event.key === '0') { state.zoom = 1; state.panX = 0; state.panY = 0; }
    else if (event.key.startsWith('Arrow')) {
      state.panX = Math.max(-130, Math.min(130, state.panX + (event.key === 'ArrowRight' ? 15 : event.key === 'ArrowLeft' ? -15 : 0)));
      state.panY = Math.max(-65, Math.min(65, state.panY + (event.key === 'ArrowDown' ? 15 : event.key === 'ArrowUp' ? -15 : 0)));
    } else return;
    event.preventDefault(); render();
  });
  document.querySelector('#about-open').addEventListener('click', () => showInfo('A country, in miniature.', 'Three little worlds inspired by Brazil. Built one pixel at a time, from the mountains of Rio to the rivers of the Amazon and the colorful streets of Salvador. These are playful interpretations of real places, made to wander through slowly.', 'No tickets. No rush. Just a little curiosity.', 'BEHIND THE PIXELS'));
  document.querySelector('#dialog-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => { if (event.target === dialog) { const bounds = dialog.getBoundingClientRect(); if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close(); } });
  new ResizeObserver(positionLabels).observe(viewer);
  document.querySelectorAll('[data-thumbnail]').forEach(thumbnail => {
    const small = new DioramaRenderer(thumbnail);
    small.state.scene = thumbnail.dataset.thumbnail;
    small.state.zoom = 1.13; small.state.panY = -18;
    small.draw(0);
  });
  chooseScene('rio');
  updateMotion();
  function animate(timestamp) {
    const delta = previousTimestamp ? Math.min(timestamp - previousTimestamp, 100) : 0;
    previousTimestamp = timestamp;
    if (state.motion && !document.hidden) elapsed += delta / 1000;
    if (state.motion && !document.hidden && timestamp - lastFrame >= 90) {
      renderer.draw(elapsed);
      lastFrame = timestamp;
    }
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
})();
