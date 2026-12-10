package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;

record CoBorrower(String name, BigDecimal annualIncome) {
    CoBorrower {
        name = name == null ? "" : name.strip();
        if (name.isEmpty()) {
            throw new InvalidValue("co-borrower name is required");
        }
        annualIncome = Money.cents(annualIncome, "co-borrower income");
        if (annualIncome.signum() <= 0) {
            throw new InvalidValue("co-borrower income must be greater than 0");
        }
    }
}
