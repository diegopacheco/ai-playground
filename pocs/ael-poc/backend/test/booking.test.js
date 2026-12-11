import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { Booking } from '../src/booking.js';

function clockAt(start) {
  const clock = { t: start, now: () => clock.t };
  return clock;
}

function statusOf(booking, id) {
  return booking.listSeats().find((s) => s.id === id).status;
}

describe('booking', () => {
  test('a seat is never sold twice', () => {
    const booking = new Booking();
    const hold = booking.holdSeats(['A1'], 'alice');
    assert.throws(() => booking.holdSeats(['A1'], 'bob'), { code: 'SeatUnavailable' });
    booking.confirmHold(hold.id);
    assert.throws(() => booking.holdSeats(['A1'], 'bob'), { code: 'SeatUnavailable' });
    assert.throws(() => booking.confirmHold(hold.id), { code: 'HoldNotFound' });
    assert.equal(booking.listOrders().filter((o) => o.seats.includes('A1')).length, 1);
  });

  test('a hold takes all seats or none', () => {
    const booking = new Booking();
    booking.holdSeats(['B2'], 'alice');
    assert.throws(() => booking.holdSeats(['B1', 'B2', 'B3'], 'bob'), { code: 'SeatUnavailable' });
    assert.equal(statusOf(booking, 'B1'), 'free');
    assert.equal(statusOf(booking, 'B3'), 'free');
  });

  test('an expired hold frees its seats and cannot be confirmed', () => {
    const clock = clockAt(1000);
    const booking = new Booking({ holdTtlMs: 5000, now: clock.now });
    const hold = booking.holdSeats(['C1', 'C2'], 'alice');
    clock.t += 4999;
    assert.equal(statusOf(booking, 'C1'), 'held');
    clock.t += 1;
    assert.equal(statusOf(booking, 'C1'), 'free');
    assert.throws(() => booking.confirmHold(hold.id), { code: 'HoldExpired' });
    assert.equal(booking.holdSeats(['C1'], 'bob').customer, 'bob');
  });

  test('a released hold frees its seats', () => {
    const booking = new Booking();
    const hold = booking.holdSeats(['D1'], 'alice');
    booking.releaseHold(hold.id);
    assert.equal(statusOf(booking, 'D1'), 'free');
  });

  test('bad holds are rejected and change nothing', () => {
    const booking = new Booking();
    assert.throws(() => booking.holdSeats(['A1', 'A1'], 'alice'), { code: 'BadRequest' });
    assert.throws(() => booking.holdSeats(['A1', 'Z9'], 'alice'), { code: 'UnknownSeat' });
    assert.throws(() => booking.holdSeats(['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7'], 'alice'), { code: 'BadRequest' });
    assert.throws(() => booking.holdSeats([], 'alice'), { code: 'BadRequest' });
    assert.throws(() => booking.holdSeats(['A1'], '  '), { code: 'BadRequest' });
    assert.ok(booking.listSeats().every((s) => s.status === 'free'));
  });

  test('random hold confirm and release runs never sell a seat twice', () => {
    let seed = 42;
    const rand = (n) => ((seed = (seed * 1103515245 + 12345) % 2147483648) % n);
    const clock = clockAt(0);
    const booking = new Booking({ rows: ['A', 'B'], perRow: 4, holdTtlMs: 50, now: clock.now });
    const ids = booking.listSeats().map((s) => s.id);
    const holds = [];
    for (let i = 0; i < 3000; i++) {
      clock.t += rand(20);
      const op = rand(3);
      try {
        if (op === 0) holds.push(booking.holdSeats([...new Set([ids[rand(8)], ids[rand(8)]])], 'c' + i).id);
        if (op === 1 && holds.length) booking.confirmHold(holds[rand(holds.length)]);
        if (op === 2 && holds.length) booking.releaseHold(holds[rand(holds.length)]);
      } catch (err) {
        assert.ok(err.code, 'unexpected error ' + err.message);
      }
    }
    const sold = booking.listOrders().flatMap((o) => o.seats);
    assert.ok(sold.length > 0);
    assert.equal(new Set(sold).size, sold.length);
    for (const id of sold) assert.equal(statusOf(booking, id), 'sold');
  });
});
