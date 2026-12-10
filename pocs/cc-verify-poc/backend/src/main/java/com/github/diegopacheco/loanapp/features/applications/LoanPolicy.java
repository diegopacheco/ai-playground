package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.features.versions.PolicyVersion;
import java.math.BigDecimal;
import java.math.MathContext;
import java.math.RoundingMode;
import java.util.List;

final class LoanPolicy {
    private static final BigDecimal TWELVE = BigDecimal.valueOf(12);
    private static final BigDecimal HUNDRED = BigDecimal.valueOf(100);
    private static final MathContext MC = MathContext.DECIMAL64;

    private LoanPolicy() {
    }

    static BigDecimal monthlyPayment(BigDecimal amount, int termMonths, BigDecimal annualRatePercent) {
        BigDecimal rate = annualRatePercent.divide(HUNDRED, MC).divide(TWELVE, MC);
        BigDecimal growth = BigDecimal.ONE.add(rate).pow(termMonths, MC);
        return amount.multiply(rate).multiply(growth)
                .divide(growth.subtract(BigDecimal.ONE), MC)
                .setScale(2, RoundingMode.HALF_EVEN);
    }

    static Decision decide(LoanCase c) {
        return judge(assess(c), c.policy(), c.state().code());
    }

    static Assessment assess(LoanCase c) {
        LoanTerms t = c.terms();
        BigDecimal payment = monthlyPayment(t.amount(), t.termMonths(), t.version().annualRatePercent());
        BigDecimal netMonthly = c.state().afterTax(c.household().grossAnnualIncome()).divide(TWELVE, 2, RoundingMode.HALF_EVEN);
        BigDecimal share = percent(payment, netMonthly);
        BigDecimal debtToIncome = percent(payment.add(c.credit().monthlyDebts()), netMonthly);
        List<Factor> factors = Scorecard.factors(c, debtToIncome);
        return new Assessment(payment, netMonthly, share, debtToIncome, Scorecard.total(factors), factors);
    }

    static Decision judge(Assessment a, PolicyVersion p, String state) {
        String tag = " (policy " + p.version() + ")";
        if (a.paymentSharePercent().compareTo(p.maxPaymentSharePercent()) > 0) {
            return new Decision.Declined(a, "payment is " + a.paymentSharePercent() + "% of monthly income after "
                    + state + " tax, over the " + p.maxPaymentSharePercent().toPlainString()
                    + "% limit, so the loan is denied whatever the score" + tag);
        }
        if (a.score() >= p.approveFrom()) {
            return new Decision.Approved(a, "repayment score " + a.score() + " of 100 is " + p.approveFrom() + " or more" + tag);
        }
        if (a.score() >= p.reviewFrom()) {
            return new Decision.NeedsReview(a, "repayment score " + a.score() + " of 100 is between " + p.reviewFrom()
                    + " and " + (p.approveFrom() - 1) + ", a reviewer decides" + tag);
        }
        return new Decision.Declined(a, "repayment score " + a.score() + " of 100 is under " + p.reviewFrom() + tag);
    }

    private static BigDecimal percent(BigDecimal part, BigDecimal whole) {
        return part.multiply(HUNDRED).divide(whole, 1, RoundingMode.HALF_EVEN);
    }
}
