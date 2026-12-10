package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.Rejected;
import java.math.BigDecimal;
import java.time.Instant;
import org.springframework.data.annotation.Id;
import org.springframework.data.relational.core.mapping.Table;

@Table("loan_applications")
record LoanApplication(@Id Long id, String applicantName, String email, BigDecimal annualIncome, BigDecimal amount,
        int termMonths, BigDecimal monthlyPayment, Status status, String reason, Instant createdAt, Instant decidedAt) {

    static LoanApplication of(Applicant applicant, LoanTerms terms, Decision decision, Instant now) {
        Status status = switch (decision) {
            case Decision.Approved a -> Status.APPROVED;
            case Decision.NeedsReview r -> Status.IN_REVIEW;
            case Decision.Declined d -> Status.REJECTED;
        };
        Instant decidedAt = status == Status.IN_REVIEW ? null : now;
        return new LoanApplication(null, applicant.name(), applicant.email(), terms.annualIncome(), terms.amount(),
                terms.termMonths(), decision.monthlyPayment(), status, decision.reason(), now, decidedAt);
    }

    LoanApplication reviewed(Status outcome, String why, Instant now) {
        if (status != Status.IN_REVIEW) {
            throw new Rejected("application " + id + " is " + status + " and cannot be reviewed again");
        }
        return new LoanApplication(id, applicantName, email, annualIncome, amount, termMonths, monthlyPayment,
                outcome, why, createdAt, now);
    }

    ApplicationView view() {
        return new ApplicationView(id, applicantName, email, annualIncome, amount, termMonths, monthlyPayment,
                status, reason, createdAt, decidedAt);
    }
}
