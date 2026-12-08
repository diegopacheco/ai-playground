package com.github.diegopacheco.pstack.features.loans;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;

import java.time.Instant;
import org.junit.jupiter.api.Test;

class LoanPolicyTest {
    @Test
    void approvesWhileTheMemberIsUnderTheLimit() {
        assertInstanceOf(LoanDecision.Approved.class, LoanPolicy.decide(2, false));
    }

    @Test
    void rejectsTheFourthActiveLoanSoOneMemberCannotEmptyTheShelves() {
        LoanDecision decision = LoanPolicy.decide(3, false);
        assertEquals(new LoanDecision.Rejected("member already has 3 active loans"), decision);
    }

    @Test
    void rejectsABookThatIsAlreadyOnLoanEvenForAMemberWithNoLoans() {
        assertEquals(new LoanDecision.Rejected("book is already on loan"), LoanPolicy.decide(0, true));
    }

    @Test
    void dueDateIsFourteenDaysAfterTheLoanFromTheInjectedClock() {
        Instant loanedAt = Instant.parse("2026-12-01T10:00:00Z");
        assertEquals(Instant.parse("2026-12-15T10:00:00Z"), LoanPolicy.dueAt(loanedAt));
    }
}
