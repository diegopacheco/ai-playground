package com.github.diegopacheco.loanapp.features.applications;

import java.math.BigDecimal;
import java.time.Instant;

public record ApplicationView(long id, String applicantName, String email, BigDecimal annualIncome, BigDecimal amount,
        int termMonths, BigDecimal monthlyPayment, Status status, String reason, Instant createdAt, Instant decidedAt) {
}
