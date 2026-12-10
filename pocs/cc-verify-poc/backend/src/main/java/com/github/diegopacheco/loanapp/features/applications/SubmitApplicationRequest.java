package com.github.diegopacheco.loanapp.features.applications;

import java.math.BigDecimal;

public record SubmitApplicationRequest(String applicantName, String email, BigDecimal annualIncome, BigDecimal amount,
        Integer termMonths) {
    Applicant applicant() {
        return new Applicant(applicantName, email);
    }

    LoanTerms terms() {
        return new LoanTerms(amount, termMonths == null ? 0 : termMonths, annualIncome);
    }
}
