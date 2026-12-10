package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;

record LoanTerms(BigDecimal amount, int termMonths, BigDecimal annualIncome) {
    static final BigDecimal MIN_AMOUNT = new BigDecimal("1000");
    static final BigDecimal MAX_AMOUNT = new BigDecimal("100000");
    static final int MIN_TERM = 6;
    static final int MAX_TERM = 60;

    LoanTerms {
        if (amount == null || amount.compareTo(MIN_AMOUNT) < 0 || amount.compareTo(MAX_AMOUNT) > 0) {
            throw new InvalidValue("amount must be between 1000 and 100000");
        }
        if (termMonths < MIN_TERM || termMonths > MAX_TERM) {
            throw new InvalidValue("term must be between 6 and 60 months");
        }
        if (annualIncome == null || annualIncome.signum() <= 0) {
            throw new InvalidValue("annual income must be greater than 0");
        }
    }
}
