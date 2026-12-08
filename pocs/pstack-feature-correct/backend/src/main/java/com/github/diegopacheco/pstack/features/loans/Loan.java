package com.github.diegopacheco.pstack.features.loans;

import java.time.Instant;
import org.springframework.data.annotation.Id;
import org.springframework.data.relational.core.mapping.Table;

@Table("loans")
record Loan(@Id Long id, long bookId, long memberId, Instant loanedAt, Instant dueAt, Instant returnedAt) {
    Loan withId(Long newId) {
        return new Loan(newId, bookId, memberId, loanedAt, dueAt, returnedAt);
    }

    Loan returned(Instant at) {
        return new Loan(id, bookId, memberId, loanedAt, dueAt, at);
    }

    boolean active() {
        return returnedAt == null;
    }

    LoanView view() {
        return new LoanView(id, bookId, memberId, loanedAt, dueAt, returnedAt, active());
    }
}
