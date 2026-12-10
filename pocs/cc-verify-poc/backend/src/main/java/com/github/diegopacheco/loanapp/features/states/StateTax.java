package com.github.diegopacheco.loanapp.features.states;

import java.math.BigDecimal;
import java.math.RoundingMode;

public record StateTax(String code, String name, BigDecimal ratePercent) {
    private static final BigDecimal HUNDRED = BigDecimal.valueOf(100);

    public BigDecimal afterTax(BigDecimal gross) {
        return gross.multiply(HUNDRED.subtract(ratePercent)).divide(HUNDRED, 2, RoundingMode.HALF_EVEN);
    }
}
