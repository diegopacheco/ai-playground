package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;

record CreditProfile(int creditScore, BigDecimal monthlyDebts, int yearsEmployed) {
    CreditProfile {
        if (creditScore < 300 || creditScore > 850) {
            throw new InvalidValue("credit score must be between 300 and 850");
        }
        monthlyDebts = Money.cents(monthlyDebts, "monthly debts");
        if (!Limits.within(monthlyDebts, BigDecimal.ZERO, Limits.MAX_MONTHLY_DEBTS)) {
            throw new InvalidValue("monthly debts must be between 0 and 100000");
        }
        if (yearsEmployed < 0 || yearsEmployed > 60) {
            throw new InvalidValue("years at current job must be between 0 and 60");
        }
    }
}
