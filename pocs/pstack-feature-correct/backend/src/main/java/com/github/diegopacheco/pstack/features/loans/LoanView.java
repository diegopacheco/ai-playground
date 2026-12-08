package com.github.diegopacheco.pstack.features.loans;

import java.time.Instant;

public record LoanView(long id, long bookId, long memberId, Instant loanedAt, Instant dueAt, Instant returnedAt, boolean active) {
}
