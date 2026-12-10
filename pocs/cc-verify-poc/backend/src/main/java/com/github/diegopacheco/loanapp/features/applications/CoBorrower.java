package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;

record CoBorrower(String name, BigDecimal annualIncome) {
    CoBorrower {
        name = name == null ? "" : name.strip();
        if (name.isEmpty() || name.length() > Limits.NAME_MAX) {
            throw new InvalidValue("co-borrower name is required and must be at most " + Limits.NAME_MAX + " characters");
        }
        annualIncome = Money.cents(annualIncome, "co-borrower income");
        if (!Limits.within(annualIncome, new BigDecimal("0.01"), Limits.MAX_YEARLY_INCOME)) {
            throw new InvalidValue("co-borrower income must be greater than 0 and at most 10000000");
        }
    }
}
