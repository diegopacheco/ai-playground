import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { BookingError } from './booking.js';

const STATUS = { BadRequest: 400, UnknownSeat: 400, HoldNotFound: 404, SeatUnavailable: 409, HoldExpired: 410 };
const STATIC = { '/': ['index.html', 'text/html'], '/app.js': ['app.js', 'text/javascript'] };

function send(res, status, body) {
  res.writeHead(status, { 'content-type': 'application/json' });
  res.end(body === undefined ? '' : JSON.stringify(body));
}

async function readJson(req) {
  let raw = '';
  for await (const chunk of req) {
    raw += chunk;
    if (raw.length > 10000) throw new BookingError('BadRequest', 'body too large');
  }
  try {
    return raw ? JSON.parse(raw) : {};
  } catch {
    throw new BookingError('BadRequest', 'body is not JSON');
  }
}

async function route(booking, frontendDir, req, res) {
  const { pathname } = new URL(req.url, 'http://localhost');
  const holdPath = pathname.match(/^\/api\/holds\/([A-Za-z0-9]+)(\/confirm)?$/);
  if (req.method === 'GET' && STATIC[pathname]) {
    const [name, type] = STATIC[pathname];
    res.writeHead(200, { 'content-type': type });
    return res.end(await readFile(join(frontendDir, name)));
  }
  if (req.method === 'GET' && pathname === '/api/seats') return send(res, 200, { seats: booking.listSeats(), holdTtlMs: booking.holdTtlMs });
  if (req.method === 'GET' && pathname === '/api/orders') return send(res, 200, booking.listOrders());
  if (req.method === 'POST' && pathname === '/api/holds') {
    const body = await readJson(req);
    return send(res, 201, booking.holdSeats(body.seats, body.customer));
  }
  if (req.method === 'POST' && holdPath && holdPath[2]) return send(res, 201, booking.confirmHold(holdPath[1]));
  if (req.method === 'DELETE' && holdPath && !holdPath[2]) {
    booking.releaseHold(holdPath[1]);
    return send(res, 204);
  }
  send(res, 404, { error: 'NotFound', message: 'no route ' + req.method + ' ' + pathname });
}

export function createServer({ booking, frontendDir }) {
  return http.createServer((req, res) => {
    route(booking, frontendDir, req, res).catch((err) => {
      if (err instanceof BookingError) return send(res, STATUS[err.code], { error: err.code, message: err.message });
      send(res, 500, { error: 'Internal', message: 'unexpected error' });
    });
  });
}
