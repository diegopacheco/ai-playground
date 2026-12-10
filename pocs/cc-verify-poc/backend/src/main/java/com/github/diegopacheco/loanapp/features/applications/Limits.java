package com.github.diegopacheco.loanapp.features.applications;

import java.math.BigDecimal;

final class Limits {
    static final int NAME_MAX = 120;
    static final int EMAIL_MAX = 200;
    static final BigDecimal MIN_YEARLY_INCOME = new BigDecimal("1200.00");
    static final BigDecimal MAX_YEARLY_INCOME = new BigDecimal("10000000.00");
    static final BigDecimal MAX_MONTHLY_DEBTS = new BigDecimal("100000.00");

    private Limits() {
    }

    static boolean within(BigDecimal value, BigDecimal min, BigDecimal max) {
        return value.compareTo(min) >= 0 && value.compareTo(max) <= 0;
    }
}
