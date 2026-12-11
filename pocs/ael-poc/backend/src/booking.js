import { createStore, seatList } from './store.js';

export const MAX_SEATS_PER_HOLD = 6;

export class BookingError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

export class Booking {
  constructor({ rows = ['A', 'B', 'C', 'D', 'E'], perRow = 8, holdTtlMs = 120000, now = () => Date.now() } = {}) {
    this.store = createStore(rows, perRow);
    this.holdTtlMs = holdTtlMs;
    this.now = now;
    this.nextHold = 1;
    this.nextOrder = 1;
  }

  freeSeats(hold) {
    for (const id of hold.seats) {
      const seat = this.store.seats.get(id);
      seat.status = 'free';
      seat.holdId = null;
    }
    this.store.holds.delete(hold.id);
  }

  expireHolds() {
    for (const hold of [...this.store.holds.values()]) {
      if (hold.expiresAt <= this.now()) {
        this.freeSeats(hold);
        this.store.expired.add(hold.id);
      }
    }
  }

  validate(seatIds, customer) {
    if (typeof customer !== 'string' || customer.trim() === '') throw new BookingError('BadRequest', 'customer is required');
    if (!Array.isArray(seatIds) || seatIds.length === 0) throw new BookingError('BadRequest', 'pick at least one seat');
    if (seatIds.length > MAX_SEATS_PER_HOLD) throw new BookingError('BadRequest', 'at most ' + MAX_SEATS_PER_HOLD + ' seats per hold');
    if (new Set(seatIds).size !== seatIds.length) throw new BookingError('BadRequest', 'a seat is listed twice');
    const unknown = seatIds.filter((id) => !this.store.seats.has(id));
    if (unknown.length > 0) throw new BookingError('UnknownSeat', 'unknown seats: ' + unknown.join(', '));
  }

  findHold(holdId) {
    this.expireHolds();
    if (this.store.expired.has(holdId)) throw new BookingError('HoldExpired', 'hold ' + holdId + ' expired');
    const hold = this.store.holds.get(holdId);
    if (!hold) throw new BookingError('HoldNotFound', 'hold ' + holdId + ' not found');
    return hold;
  }

  listSeats() {
    this.expireHolds();
    return seatList(this.store);
  }

  holdSeats(seatIds, customer) {
    this.validate(seatIds, customer);
    this.expireHolds();
    const taken = seatIds.filter((id) => this.store.seats.get(id).status !== 'free');
    if (taken.length > 0) throw new BookingError('SeatUnavailable', 'seats not free: ' + taken.join(', '));
    const hold = { id: 'H' + this.nextHold++, seats: [...seatIds], customer: customer.trim(), expiresAt: this.now() + this.holdTtlMs };
    for (const id of seatIds) {
      const seat = this.store.seats.get(id);
      seat.status = 'held';
      seat.holdId = hold.id;
    }
    this.store.holds.set(hold.id, hold);
    return { ...hold };
  }

  confirmHold(holdId) {
    const hold = this.findHold(holdId);
    for (const id of hold.seats) {
      const seat = this.store.seats.get(id);
      seat.status = 'sold';
      seat.holdId = null;
    }
    this.store.holds.delete(hold.id);
    const order = { id: 'O' + this.nextOrder++, seats: hold.seats, customer: hold.customer, soldAt: this.now() };
    this.store.orders.push(order);
    return { ...order };
  }

  releaseHold(holdId) {
    this.freeSeats(this.findHold(holdId));
  }

  listOrders() {
    return this.store.orders.map((order) => ({ ...order }));
  }
}
