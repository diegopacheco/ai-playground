package com.github.diegopacheco.loanapp.features.applications;

import java.math.BigDecimal;
import java.util.List;

final class Scorecard {
    static final int CREDIT_MAX = 40;
    static final int DEBT_MAX = 30;
    static final int JOB_MAX = 15;
    static final int TERM_MAX = 10;
    static final int CO_BORROWER_MAX = 5;

    private Scorecard() {
    }

    static List<Factor> factors(LoanCase c, BigDecimal debtToIncomePercent) {
        CreditProfile credit = c.credit();
        int months = c.terms().termMonths();
        return List.of(
                new Factor("Credit score", creditPoints(credit.creditScore()), CREDIT_MAX,
                        "credit score " + credit.creditScore() + " on a 300 to 850 scale"),
                new Factor("Debt to income", debtPoints(debtToIncomePercent), DEBT_MAX,
                        "monthly debts plus this payment take " + debtToIncomePercent
                                + "% of income after tax; 20% or less is best, over 43% earns nothing"),
                new Factor("Job stability", jobPoints(credit.yearsEmployed()), JOB_MAX,
                        credit.yearsEmployed() + (credit.yearsEmployed() == 1 ? " year" : " years") + " at current job; 5 or more is best"),
                new Factor("Loan term", termPoints(months), TERM_MAX,
                        months + " months; 24 or less is best, over 48 earns nothing"),
                new Factor("Co-borrower", c.household().hasCoBorrower() ? CO_BORROWER_MAX : 0, CO_BORROWER_MAX,
                        c.household().hasCoBorrower() ? "co-borrower " + c.household().coBorrower().name() + " shares the debt"
                                : "no co-borrower"));
    }

    static int total(List<Factor> factors) {
        return factors.stream().mapToInt(Factor::points).sum();
    }

    static int creditPoints(int creditScore) {
        return (creditScore - 300) * CREDIT_MAX / 550;
    }

    static int debtPoints(BigDecimal debtToIncomePercent) {
        if (debtToIncomePercent.compareTo(BigDecimal.valueOf(20)) <= 0) {
            return DEBT_MAX;
        }
        if (debtToIncomePercent.compareTo(BigDecimal.valueOf(36)) <= 0) {
            return 20;
        }
        if (debtToIncomePercent.compareTo(BigDecimal.valueOf(43)) <= 0) {
            return 10;
        }
        return 0;
    }

    static int jobPoints(int years) {
        if (years < 1) {
            return 0;
        }
        if (years < 2) {
            return 5;
        }
        return years < 5 ? 10 : JOB_MAX;
    }

    static int termPoints(int months) {
        if (months <= 24) {
            return TERM_MAX;
        }
        return months <= 48 ? 5 : 0;
    }
}
