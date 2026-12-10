package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;
import java.math.RoundingMode;

final class Money {
    private Money() {
    }

    static BigDecimal cents(BigDecimal value, String field) {
        if (value == null) {
            throw new InvalidValue(field + " is required");
        }
        try {
            return value.setScale(2, RoundingMode.UNNECESSARY);
        } catch (ArithmeticException e) {
            throw new InvalidValue(field + " cannot have more than 2 decimals");
        }
    }
}
