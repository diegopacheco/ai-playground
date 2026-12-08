package com.github.diegopacheco.pstack.features.loans;

import java.time.Duration;
import java.time.Instant;

public final class LoanPolicy {
    public static final int MAX_ACTIVE_LOANS = 3;
    public static final Duration LOAN_PERIOD = Duration.ofDays(14);

    private LoanPolicy() {
    }

    public static LoanDecision decide(long activeLoansOfMember, boolean bookOnLoan) {
        if (bookOnLoan) {
            return new LoanDecision.Rejected("book is already on loan");
        }
        if (activeLoansOfMember >= MAX_ACTIVE_LOANS) {
            return new LoanDecision.Rejected("member already has " + MAX_ACTIVE_LOANS + " active loans");
        }
        return new LoanDecision.Approved();
    }

    public static Instant dueAt(Instant loanedAt) {
        return loanedAt.plus(LOAN_PERIOD);
    }
}
