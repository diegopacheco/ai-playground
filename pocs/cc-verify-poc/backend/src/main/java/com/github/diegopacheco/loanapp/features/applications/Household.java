package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;

record Household(BigDecimal applicantIncome, CoBorrower coBorrower) {
    Household {
        applicantIncome = Money.cents(applicantIncome, "annual income");
        if (applicantIncome.signum() <= 0) {
            throw new InvalidValue("annual income must be greater than 0");
        }
    }

    static Household alone(BigDecimal applicantIncome) {
        return new Household(applicantIncome, null);
    }

    boolean hasCoBorrower() {
        return coBorrower != null;
    }

    BigDecimal grossAnnualIncome() {
        return hasCoBorrower() ? applicantIncome.add(coBorrower.annualIncome()) : applicantIncome;
    }
}
