package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.Rejected;
import java.math.BigDecimal;
import java.time.Instant;
import java.util.List;
import org.springframework.data.annotation.Id;
import org.springframework.data.annotation.Version;
import org.springframework.data.relational.core.mapping.MappedCollection;
import org.springframework.data.relational.core.mapping.Table;

@Table("loan_applications")
record LoanApplication(@Id Long id, @Version Long rowVersion, String applicantName, String email, String state,
        BigDecimal stateTaxPercent, BigDecimal annualIncome, String coBorrowerName, BigDecimal coBorrowerIncome,
        BigDecimal amount, int termMonths, int creditScore, BigDecimal monthlyDebts, int yearsEmployed,
        String policyVersion, String termsVersion, BigDecimal annualRatePercent, BigDecimal monthlyPayment,
        BigDecimal netMonthlyIncome, BigDecimal paymentSharePercent, BigDecimal debtToIncomePercent, int score,
        Status status, String reason, String decidedBy, String reviewNote, Instant createdAt, Instant decidedAt,
        @MappedCollection(idColumn = "application_id", keyColumn = "position") List<Factor> factors) {

    static final String POLICY = "policy";
    static final String REVIEWER = "reviewer";

    static LoanApplication of(Applicant applicant, LoanCase c, Decision decision, Instant now) {
        Status status = switch (decision) {
            case Decision.Approved a -> Status.APPROVED;
            case Decision.NeedsReview r -> Status.IN_REVIEW;
            case Decision.Declined d -> Status.REJECTED;
        };
        boolean open = status == Status.IN_REVIEW;
        Household h = c.household();
        LoanTerms t = c.terms();
        Assessment a = decision.assessment();
        return new LoanApplication(null, null, applicant.name(), applicant.email(), c.state().code(),
                c.state().ratePercent(), h.applicantIncome(), h.hasCoBorrower() ? h.coBorrower().name() : null,
                h.hasCoBorrower() ? h.coBorrower().annualIncome() : null, t.amount(), t.termMonths(),
                c.credit().creditScore(), c.credit().monthlyDebts(), c.credit().yearsEmployed(), c.policy().version(),
                t.version().version(), t.version().annualRatePercent(), a.monthlyPayment(), a.netMonthlyIncome(),
                a.paymentSharePercent(), a.debtToIncomePercent(), a.score(), status, decision.reason(),
                open ? null : POLICY, null, now, open ? null : now, a.factors());
    }

    LoanApplication reviewed(Status outcome, ReviewNote note, Instant now) {
        if (status != Status.IN_REVIEW) {
            throw new Rejected("application " + id + " is " + status + " and cannot be reviewed again");
        }
        if (outcome == Status.IN_REVIEW) {
            throw new Rejected("a review must approve or reject");
        }
        return new LoanApplication(id, rowVersion, applicantName, email, state, stateTaxPercent, annualIncome,
                coBorrowerName, coBorrowerIncome, amount, termMonths, creditScore, monthlyDebts, yearsEmployed,
                policyVersion, termsVersion, annualRatePercent, monthlyPayment, netMonthlyIncome, paymentSharePercent,
                debtToIncomePercent, score, outcome, reason, REVIEWER, note.text(), createdAt, now, factors);
    }

    ApplicationView view() {
        return new ApplicationView(id, applicantName, email, state, stateTaxPercent, annualIncome, coBorrowerName,
                coBorrowerIncome, amount, termMonths, creditScore, monthlyDebts, yearsEmployed, policyVersion,
                termsVersion, annualRatePercent, monthlyPayment, netMonthlyIncome, paymentSharePercent,
                debtToIncomePercent, score, status, reason, decidedBy, reviewNote, createdAt, decidedAt, factors);
    }
}
