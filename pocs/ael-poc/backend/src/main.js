import { fileURLToPath } from 'node:url';
import { Booking } from './booking.js';
import { createServer } from './server.js';

const port = Number(process.env.PORT || 8091);
const holdTtlMs = Number(process.env.HOLD_TTL_SECONDS || 120) * 1000;
const frontendDir = fileURLToPath(new URL('../../frontend/', import.meta.url));

createServer({ booking: new Booking({ holdTtlMs }), frontendDir }).listen(port, () => {
  console.log('seat booking on http://localhost:' + port);
});
