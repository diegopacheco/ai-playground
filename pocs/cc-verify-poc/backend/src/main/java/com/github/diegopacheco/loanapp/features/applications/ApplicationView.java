package com.github.diegopacheco.loanapp.features.applications;

import java.math.BigDecimal;
import java.time.Instant;
import java.util.List;

public record ApplicationView(long id, String applicantName, String email, String state, BigDecimal stateTaxPercent,
        BigDecimal annualIncome, String coBorrowerName, BigDecimal coBorrowerIncome, BigDecimal amount, int termMonths,
        int creditScore, BigDecimal monthlyDebts, int yearsEmployed, String policyVersion, String termsVersion,
        BigDecimal annualRatePercent, BigDecimal monthlyPayment, BigDecimal netMonthlyIncome,
        BigDecimal paymentSharePercent, BigDecimal debtToIncomePercent, int score, Status status, String reason,
        String decidedBy, String reviewNote, Instant createdAt, Instant decidedAt, List<Factor> factors) {
}
