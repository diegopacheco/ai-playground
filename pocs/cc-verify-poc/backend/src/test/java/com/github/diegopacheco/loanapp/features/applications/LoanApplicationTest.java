package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.github.diegopacheco.loanapp.platform.Rejected;
import java.time.Instant;
import org.junit.jupiter.api.Test;

class LoanApplicationTest {
    private static final Instant NOW = Instant.parse("2026-12-09T10:00:00Z");
    private static final Instant LATER = Instant.parse("2026-12-10T10:00:00Z");
    private static final Applicant ANA = new Applicant("Ana", "ana@bank.test");
    private static final ReviewNote NOTE = new ReviewNote("pay stubs checked, income is stable");

    @Test
    void automaticDecisionsAreFinalAndRecordWhoDecidedAndUnderWhichVersions() {
        LoanApplication approved = submit(Cases.loan());
        assertEquals(Status.APPROVED, approved.status());
        assertEquals("policy", approved.decidedBy());
        assertEquals(NOW, approved.decidedAt());
        assertEquals("P1", approved.policyVersion());
        assertEquals("T1", approved.termsVersion());
        assertEquals(5, approved.factors().size());
        assertThrows(Rejected.class, () -> approved.reviewed(Status.REJECTED, NOTE, LATER));
    }

    @Test
    void aReviewKeepsThePolicyExplanationAndAddsTheReviewersReason() {
        LoanApplication open = submit(Cases.loan().income("8480"));
        assertEquals(Status.IN_REVIEW, open.status());
        assertNull(open.decidedBy());
        assertNull(open.decidedAt());
        LoanApplication done = open.reviewed(Status.REJECTED, NOTE, LATER);
        assertEquals(Status.REJECTED, done.status());
        assertEquals("reviewer", done.decidedBy());
        assertEquals(NOTE.text(), done.reviewNote());
        assertEquals(open.reason(), done.reason());
        assertEquals(open.factors(), done.factors());
        assertEquals(open.score(), done.score());
        assertEquals(LATER, done.decidedAt());
    }

    @Test
    void aReviewedApplicationCannotBeFlippedAndAReviewCannotLeaveItOpen() {
        LoanApplication open = submit(Cases.loan().income("8480"));
        LoanApplication done = open.reviewed(Status.APPROVED, NOTE, LATER);
        assertThrows(Rejected.class, () -> done.reviewed(Status.REJECTED, NOTE, LATER));
        assertThrows(Rejected.class, () -> open.reviewed(Status.IN_REVIEW, NOTE, LATER));
    }

    @Test
    void deniedApplicationsAreFinal() {
        LoanApplication denied = submit(Cases.loan().income("8000"));
        assertEquals(Status.REJECTED, denied.status());
        assertThrows(Rejected.class, () -> denied.reviewed(Status.APPROVED, NOTE, LATER));
    }

    private static LoanApplication submit(Cases cases) {
        LoanCase c = cases.build();
        return LoanApplication.of(ANA, c, LoanPolicy.decide(c), NOW);
    }
}
