export function createStore(rows, perRow) {
  const seats = new Map();
  for (const row of rows) {
    for (let n = 1; n <= perRow; n++) {
      const id = row + n;
      seats.set(id, { id, status: 'free', holdId: null });
    }
  }
  return { seats, holds: new Map(), orders: [], expired: new Set() };
}

export function seatList(store) {
  return [...store.seats.values()].map(({ id, status }) => ({ id, status }));
}
