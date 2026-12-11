import ael
import ael.impl
import ael.ref

ael.Requirement("sell_venue_seats") {
    title = "Sell venue seats online"
    statement = "Fans pick up to 6 seats, hold them for a limited time, and confirm the hold into an order."
}

ael.Interface("booking_http_api") {
    mechanism = "api"
    compatibility = "JSON over HTTP under /api, backward-compatible within v1"
    title = "Booking HTTP API"
    statement = "GET /api/seats, GET /api/orders, POST /api/holds, POST /api/holds/{id}/confirm and DELETE /api/holds/{id}."
    preserves = [ref.invariant("seat_sold_once")]
}

ael.Config(ref.component("booking"), "hold_ttl") {
    set_at = "boot"
    default = "120s"
    title = "Hold time to live"
    statement = "How long a hold keeps its seats before they return to free, read from HOLD_TTL_SECONDS."
}

ael.Assumption("single_server_process") {
    title = "One server process per venue"
    statement = "Exactly one Node.js process owns the seat map, and its event loop runs each booking call to the end before the next one starts."
    if_broken = "Two processes would each keep their own seat map and could sell the same seat twice."
}

ael.Invariant("seat_sold_once") {
    category = "safety"
    title = "A seat is sold once"
    statement = "A seat appears in at most one order, and a sold seat never goes back to free or held."
    scope = [ref.component("booking"), ref.component("store").state("seat_map")]
    assumes = [ref.assumption("single_server_process")]
}

ael.Invariant("hold_all_or_nothing") {
    category = "consistency"
    title = "A hold takes all seats or none"
    statement = "When any requested seat is not free, or the request is invalid, the hold fails and no seat changes status."
    scope = [ref.component("booking").operation("hold_seats")]
}

ael.Invariant("expired_hold_frees_seats") {
    category = "liveness"
    title = "An expired hold frees its seats"
    statement = "Once now reaches a hold's expiresAt, its seats are free on the next booking call and the hold can no longer be confirmed."
    scope = [ref.component("booking")]
}

ael.Component("store") {
    runtime = "in_process_js_module"
    title = "Seat store"
    statement = "Builds the venue seat map, the hold table and the order list, and turns the seat map into a read-only list."
    forbids = [
        ael.Forbid(ref.component("booking")) { reason = "The store is a data leaf; booking rules live above it, never inside it." }
        ael.Forbid(ref.component("api")) { reason = "The store never knows about HTTP." }
    ]
}

ael.State(ref.component("store"), "seat_map") {
    form = "store"
    persistence = "memory"
    access = "shared_write"
    concurrency = "single_owner"
    consistency = "linearizable inside one process"
    phases = ["free", "held", "sold"]
    transitions = [
        ael.Transition {
            from = "free"
            to = "held"
            via = [ref.component("booking").operation("hold_seats")]
            condition = "every requested seat is free"
        }
        ael.Transition {
            from = "held"
            to = "sold"
            via = [ref.component("booking").operation("confirm_hold")]
            condition = "the hold exists and has not expired"
        }
        ael.Transition {
            from = "held"
            to = "free"
            via = [ref.component("booking").operation("release_hold"), ref.component("booking").operation("expire_holds")]
            condition = "the fan releases the hold or its time to live runs out"
        }
    ]
    title = "Seat map"
    statement = "Status of every seat in the venue: free, held by one hold, or sold."
    preserves = [ref.invariant("seat_sold_once")]
}

ael.Component("booking") {
    runtime = "in_process_js_module"
    title = "Booking engine"
    statement = "Owns every seat status change: hold, confirm, release and expiry."
    uses = [ael.Use(ref.component("store")) { purpose = "Creates the seat map and writes seat status." }]
    forbids = [ael.Forbid(ref.component("api")) { reason = "Booking rules never call up into HTTP handlers." }]
    satisfies = [ref.requirement("sell_venue_seats")]
    preserves = [ref.invariant("seat_sold_once"), ref.invariant("expired_hold_frees_seats")]
}

ael.Operation(ref.component("booking"), "expire_holds") {
    title = "Expire holds"
    statement = "Frees the seats of every hold whose expiresAt is reached and records the hold id as expired."
    calls = []
    writes = [ref.component("store").state("seat_map")]
    post = ["No hold with expiresAt at or before now keeps seats held."]
    preserves = [ref.invariant("expired_hold_frees_seats")]
}

ael.Operation(ref.component("booking"), "hold_seats") {
    interface = ref.interface("booking_http_api")
    title = "Hold seats"
    statement = "Validates the request, expires old holds, then marks every requested seat held under one new hold."
    calls = [ref.component("booking").operation("expire_holds")]
    reads = [ref.component("store").state("seat_map")]
    writes = [ref.component("store").state("seat_map")]
    pre = ["customer is a non-empty string", "1 to 6 distinct seat ids that exist"]
    post = ["Every requested seat is held by the returned hold.", "On any error no seat changed status."]
    errors = {
        BadRequest = "Invalid customer or seat list; nothing changes. HTTP 400."
        UnknownSeat = "A seat id is not in the venue; nothing changes. HTTP 400."
        SeatUnavailable = "At least one seat is held or sold; nothing changes. HTTP 409."
    }
    satisfies = [ref.requirement("sell_venue_seats")]
    preserves = [ref.invariant("hold_all_or_nothing"), ref.invariant("seat_sold_once")]
}

ael.Operation(ref.component("booking"), "confirm_hold") {
    interface = ref.interface("booking_http_api")
    title = "Confirm hold"
    statement = "Turns a live hold into an order and marks its seats sold."
    calls = [ref.component("booking").operation("expire_holds")]
    writes = [ref.component("store").state("seat_map")]
    post = ["The seats are sold and appear in exactly one new order.", "The hold id no longer exists."]
    errors = {
        HoldExpired = "The hold ran out of time; its seats are already free. HTTP 410."
        HoldNotFound = "Unknown or already used hold id. HTTP 404."
    }
    preserves = [ref.invariant("seat_sold_once")]
}

ael.Operation(ref.component("booking"), "release_hold") {
    interface = ref.interface("booking_http_api")
    title = "Release hold"
    statement = "Frees the seats of a live hold and deletes it."
    calls = [ref.component("booking").operation("expire_holds")]
    writes = [ref.component("store").state("seat_map")]
    errors = {
        HoldExpired = "The hold already ran out of time. HTTP 410."
        HoldNotFound = "Unknown or already used hold id. HTTP 404."
    }
}

ael.Component("api") {
    runtime = "node_http_server"
    title = "HTTP API"
    statement = "Parses HTTP requests, calls the booking engine, maps booking error codes to HTTP status, and serves the UI files."
    implements = [ref.interface("booking_http_api")]
    uses = [ael.Use(ref.component("booking")) { purpose = "Every seat change goes through booking operations." }]
    forbids = [ael.Forbid(ref.component("store")) {
        reason = "Writing the seat map from a handler skips the hold checks and can sell a seat twice."
        per = [ref.invariant("seat_sold_once")]
    }]
}

ael.Operation(ref.component("api"), "handle_request") {
    interface = ref.interface("booking_http_api")
    title = "Handle request"
    statement = "Routes one HTTP request to a booking operation and never lets an error become a 500 when it has a booking code."
    calls = [
        ref.component("booking").operation("hold_seats")
        ref.component("booking").operation("confirm_hold")
        ref.component("booking").operation("release_hold")
    ]
    errors = {
        BadRequest = "Body over 10000 bytes or not JSON. HTTP 400."
        NotFound = "No route. HTTP 404."
    }
}

ael.Component("ui") {
    runtime = "browser"
    title = "Booking UI"
    statement = "Seat grid page that talks to the API over HTTP and polls seats every 2 seconds."
    consumes = [ref.interface("booking_http_api")]
    forbids = [
        ael.Forbid(ref.component("booking")) { reason = "The browser reaches booking only over HTTP." }
        ael.Forbid(ref.component("store")) { reason = "The browser never sees the seat map directly." }
    ]
}

ael.Decision("in_memory_single_process") {
    title = "In-memory seat map in one process"
    statement = "The seat map lives in the memory of one Node.js process, and the event loop serializes every booking call."
    rationale = "Each booking call is synchronous, so no two calls interleave and the seat check and the seat write happen as one step without locks."
    governs = [ref.component("store"), ref.component("booking")]
    motivated_by = [ref.invariant("seat_sold_once")]
    assumes = [ref.assumption("single_server_process")]
    rejected_alternatives = {
        database_row_locks = "Needs a database server and a container for a single venue; adds setup with no gain at this size."
        async_seat_check = "An await between the free check and the write lets two requests both see the seat free."
    }
}

ael.Decision("lazy_expiry") {
    title = "Expire holds on every booking call"
    statement = "Expired holds are freed at the start of each booking call instead of by a timer."
    rationale = "A seat is never shown held after its hold expired, and tests control time with an injected clock."
    governs = [ref.component("booking").operation("expire_holds")]
    motivated_by = [ref.invariant("expired_hold_frees_seats")]
    rejected_alternatives = {
        interval_sweeper = "Between ticks an expired hold still blocks its seats, and timers make tests slow and flaky."
    }
}

impl.Bind(ref.component("store")) {
    owns = [impl.glob("backend/src/store.js")]
    code = [impl.symbol("createStore")]
}

impl.Bind(ref.component("booking")) {
    owns = [impl.glob("backend/src/booking.js")]
    code = [impl.symbol("Booking")]
}

impl.Bind(ref.component("api")) {
    owns = [impl.glob("backend/src/server.js"), impl.glob("backend/src/main.js")]
    code = [impl.symbol("createServer")]
}

impl.Bind(ref.component("ui")) {
    owns = [impl.glob("frontend/**")]
}

impl.Bind(ref.component("booking").operation("hold_seats")) {
    code = [impl.symbol("Booking::holdSeats")]
}

impl.Bind(ref.component("booking").operation("confirm_hold")) {
    code = [impl.symbol("Booking::confirmHold")]
}

impl.Bind(ref.component("booking").operation("release_hold")) {
    code = [impl.symbol("Booking::releaseHold")]
}

impl.Bind(ref.component("booking").operation("expire_holds")) {
    code = [impl.symbol("Booking::expireHolds")]
}

impl.Bind(ref.component("api").operation("handle_request")) {
    code = [impl.symbol("route")]
    verified_by = [impl.symbol("api::bad_input_is_a_4xx_never_a_500"), impl.symbol("api::hold_then_confirm_sells_the_seats")]
}

impl.Bind(ref.invariant("seat_sold_once")) {
    verified_by = [
        impl.symbol("booking::a_seat_is_never_sold_twice")
        impl.symbol("booking::random_hold_confirm_and_release_runs_never_sell_a_seat_twice")
        impl.symbol("api::parallel_holds_on_one_seat_give_exactly_one_winner")
    ]
}

impl.Bind(ref.invariant("hold_all_or_nothing")) {
    verified_by = [
        impl.symbol("booking::a_hold_takes_all_seats_or_none")
        impl.symbol("booking::bad_holds_are_rejected_and_change_nothing")
    ]
}

impl.Bind(ref.invariant("expired_hold_frees_seats")) {
    verified_by = [
        impl.symbol("booking::an_expired_hold_frees_its_seats_and_cannot_be_confirmed")
        impl.symbol("api::confirm_after_expiry_is_410_and_the_seat_is_free_again")
    ]
}
