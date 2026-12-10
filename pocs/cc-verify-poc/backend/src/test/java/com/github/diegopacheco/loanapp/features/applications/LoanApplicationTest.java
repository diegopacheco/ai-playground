package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.github.diegopacheco.loanapp.platform.Rejected;
import java.math.BigDecimal;
import java.time.Instant;
import org.junit.jupiter.api.Test;

class LoanApplicationTest {
    private static final Instant NOW = Instant.parse("2026-12-09T10:00:00Z");
    private static final Instant LATER = Instant.parse("2026-12-10T10:00:00Z");
    private static final Applicant ANA = new Applicant("Ana", "ana@bank.test");

    @Test
    void automaticDecisionsAreFinalAndCarryTheDecisionTime() {
        LoanApplication approved = submitted("90000");
        assertEquals(Status.APPROVED, approved.status());
        assertEquals(NOW, approved.decidedAt());
        assertThrows(Rejected.class, () -> approved.reviewed(Status.REJECTED, "no", LATER));
    }

    @Test
    void reviewCasesStayOpenUntilAReviewerDecides() {
        LoanApplication open = submitted("10000");
        assertEquals(Status.IN_REVIEW, open.status());
        assertNull(open.decidedAt());
        LoanApplication done = open.reviewed(Status.APPROVED, "approved by a reviewer", LATER);
        assertEquals(Status.APPROVED, done.status());
        assertEquals(LATER, done.decidedAt());
        assertNotNull(done.reason());
    }

    @Test
    void aReviewedApplicationCannotBeFlippedByASecondReview() {
        LoanApplication done = submitted("10000").reviewed(Status.REJECTED, "rejected by a reviewer", LATER);
        assertThrows(Rejected.class, () -> done.reviewed(Status.APPROVED, "approved by a reviewer", LATER));
    }

    @Test
    void declinedApplicationsAreFinalToo() {
        LoanApplication declined = submitted("5000");
        assertEquals(Status.REJECTED, declined.status());
        assertThrows(Rejected.class, () -> declined.reviewed(Status.APPROVED, "x", LATER));
    }

    private static LoanApplication submitted(String income) {
        LoanTerms terms = new LoanTerms(new BigDecimal("10000"), 36, new BigDecimal(income));
        return LoanApplication.of(ANA, terms, LoanPolicy.decide(terms), NOW);
    }
}
