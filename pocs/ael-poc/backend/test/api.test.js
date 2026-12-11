import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { Booking } from '../src/booking.js';
import { createServer } from '../src/server.js';

const frontendDir = fileURLToPath(new URL('../../frontend/', import.meta.url));
const clock = { t: 0, now: () => clock.t };
let server;
let base;

async function call(method, path, body) {
  const res = await fetch(base + path, { method, headers: { 'content-type': 'application/json' }, body: body && JSON.stringify(body) });
  const text = await res.text();
  return { status: res.status, body: text && res.headers.get('content-type') === 'application/json' ? JSON.parse(text) : text };
}

describe('api', () => {
  before(async () => {
    server = createServer({ booking: new Booking({ holdTtlMs: 1000, now: clock.now }), frontendDir });
    await new Promise((resolve) => server.listen(0, resolve));
    base = 'http://localhost:' + server.address().port;
  });

  after(() => server.close());

  test('parallel holds on one seat give exactly one winner', async () => {
    const results = await Promise.all(Array.from({ length: 25 }, (_, i) => call('POST', '/api/holds', { seats: ['E5'], customer: 'fan' + i })));
    assert.equal(results.filter((r) => r.status === 201).length, 1);
    assert.equal(results.filter((r) => r.status === 409).length, 24);
  });

  test('hold then confirm sells the seats', async () => {
    const hold = await call('POST', '/api/holds', { seats: ['A1', 'A2'], customer: 'alice' });
    assert.equal(hold.status, 201);
    const order = await call('POST', '/api/holds/' + hold.body.id + '/confirm');
    assert.equal(order.status, 201);
    assert.deepEqual(order.body.seats, ['A1', 'A2']);
    const seats = (await call('GET', '/api/seats')).body.seats;
    assert.equal(seats.find((s) => s.id === 'A1').status, 'sold');
  });

  test('confirm after expiry is 410 and the seat is free again', async () => {
    const hold = await call('POST', '/api/holds', { seats: ['B1'], customer: 'bob' });
    clock.t += 1000;
    assert.equal((await call('POST', '/api/holds/' + hold.body.id + '/confirm')).status, 410);
    assert.equal((await call('POST', '/api/holds', { seats: ['B1'], customer: 'carol' })).status, 201);
  });

  test('bad input is a 4xx never a 500', async () => {
    assert.equal((await call('POST', '/api/holds', { seats: 'A3', customer: 'x' })).status, 400);
    assert.equal((await call('POST', '/api/holds', { seats: ['Q1'], customer: 'x' })).status, 400);
    assert.equal((await call('POST', '/api/holds/H999/confirm')).status, 404);
    assert.equal((await call('DELETE', '/api/holds/H999')).status, 404);
    const res = await fetch(base + '/api/holds', { method: 'POST', body: '{bad' });
    assert.equal(res.status, 400);
  });

  test('serves the ui', async () => {
    const page = await call('GET', '/');
    assert.equal(page.status, 200);
    assert.match(page.body, /Seat Booking/);
  });
});
