package com.github.diegopacheco.loanapp.features.applications;

import java.math.BigDecimal;
import java.math.MathContext;
import java.math.RoundingMode;

final class LoanPolicy {
    static final BigDecimal ANNUAL_RATE = new BigDecimal("0.09");
    static final BigDecimal APPROVE_UP_TO = new BigDecimal("0.30");
    static final BigDecimal REVIEW_UP_TO = new BigDecimal("0.45");
    private static final BigDecimal TWELVE = BigDecimal.valueOf(12);
    private static final MathContext MC = MathContext.DECIMAL64;

    private LoanPolicy() {
    }

    static BigDecimal monthlyPayment(BigDecimal amount, int termMonths) {
        BigDecimal rate = ANNUAL_RATE.divide(TWELVE, MC);
        BigDecimal growth = BigDecimal.ONE.add(rate).pow(termMonths, MC);
        return amount.multiply(rate).multiply(growth)
                .divide(growth.subtract(BigDecimal.ONE), MC)
                .setScale(2, RoundingMode.HALF_EVEN);
    }

    static Decision decide(LoanTerms terms) {
        BigDecimal payment = monthlyPayment(terms.amount(), terms.termMonths());
        BigDecimal monthlyIncome = terms.annualIncome().divide(TWELVE, MC);
        BigDecimal share = payment.divide(monthlyIncome, MC);
        String percent = share.movePointRight(2).setScale(1, RoundingMode.HALF_EVEN) + "%";
        if (share.compareTo(APPROVE_UP_TO) <= 0) {
            return new Decision.Approved(payment, "payment is " + percent + " of monthly income, at or under 30%");
        }
        if (share.compareTo(REVIEW_UP_TO) <= 0) {
            return new Decision.NeedsReview(payment, "payment is " + percent + " of monthly income, between 30% and 45%");
        }
        return new Decision.Declined(payment, "payment is " + percent + " of monthly income, over 45%");
    }
}
