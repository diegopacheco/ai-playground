const state = { seats: [], picked: new Set(), hold: null };
const $ = (id) => document.getElementById(id);

async function api(method, path, body) {
  const res = await fetch(path, { method, headers: { 'content-type': 'application/json' }, body: body && JSON.stringify(body) });
  const data = res.status === 204 ? null : await res.json();
  if (!res.ok) throw new Error(data.message);
  return data;
}

function say(text, kind) {
  $('msg').textContent = text;
  $('msg').className = 'msg ' + (kind || '');
}

function renderGrid() {
  const rows = {};
  for (const seat of state.seats) (rows[seat.id[0]] ||= []).push(seat);
  $('grid').innerHTML = '';
  for (const [name, seats] of Object.entries(rows)) {
    const row = document.createElement('div');
    row.className = 'row';
    row.innerHTML = '<span>' + name + '</span>';
    for (const seat of seats) {
      const btn = document.createElement('button');
      const picked = state.picked.has(seat.id);
      btn.className = 'seat ' + (picked ? 'picked' : seat.status);
      btn.textContent = seat.id;
      btn.dataset.seat = seat.id;
      btn.onclick = () => togglePick(seat);
      row.appendChild(btn);
    }
    $('grid').appendChild(row);
  }
}

function renderPanel() {
  $('picked').textContent = state.picked.size ? 'Picked: ' + [...state.picked].join(', ') : 'No seats picked.';
  const left = state.hold ? Math.max(0, Math.round((state.hold.expiresAt - Date.now()) / 1000)) : 0;
  $('hold').textContent = state.hold ? 'Hold ' + state.hold.id + ' on ' + state.hold.seats.join(', ') + ', expires in ' + left + 's' : '';
  $('holdBtn').disabled = !!state.hold || state.picked.size === 0;
  $('confirmBtn').disabled = !state.hold;
  $('releaseBtn').disabled = !state.hold;
}

function togglePick(seat) {
  if (state.hold || seat.status !== 'free') return;
  state.picked.has(seat.id) ? state.picked.delete(seat.id) : state.picked.add(seat.id);
  renderGrid();
  renderPanel();
}

async function refresh() {
  const [{ seats }, orders] = await Promise.all([api('GET', '/api/seats'), api('GET', '/api/orders')]);
  state.seats = seats;
  for (const id of state.picked) if (seats.find((s) => s.id === id).status !== 'free') state.picked.delete(id);
  $('orders').innerHTML = orders.map((o) => '<li>' + o.id + ': ' + o.customer + ' bought ' + o.seats.join(', ') + '</li>').join('') || '<li>none yet</li>';
  renderGrid();
  renderPanel();
}

async function run(action, okText) {
  try {
    await action();
    say(okText, 'ok');
  } catch (err) {
    say(err.message, 'error');
  }
  await refresh();
}

$('holdBtn').onclick = () => run(async () => {
  state.hold = await api('POST', '/api/holds', { seats: [...state.picked], customer: $('customer').value });
  state.picked.clear();
}, 'Seats held.');

$('confirmBtn').onclick = () => run(async () => {
  const hold = state.hold;
  state.hold = null;
  await api('POST', '/api/holds/' + hold.id + '/confirm');
}, 'Order confirmed.');

$('releaseBtn').onclick = () => run(async () => {
  const hold = state.hold;
  state.hold = null;
  await api('DELETE', '/api/holds/' + hold.id);
}, 'Hold released.');

setInterval(renderPanel, 1000);
setInterval(refresh, 2000);
refresh();
