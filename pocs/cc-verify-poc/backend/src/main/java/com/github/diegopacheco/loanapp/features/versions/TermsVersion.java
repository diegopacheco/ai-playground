package com.github.diegopacheco.loanapp.features.versions;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;

public record TermsVersion(String version, String name, BigDecimal annualRatePercent, BigDecimal minAmount,
        BigDecimal maxAmount, int minTermMonths, int maxTermMonths) {
    public TermsVersion {
        if (annualRatePercent.signum() <= 0 || minAmount.signum() <= 0 || minAmount.compareTo(maxAmount) >= 0
                || minTermMonths < 1 || minTermMonths >= maxTermMonths) {
            throw new InvalidValue("terms " + version + " are not consistent");
        }
    }

    public boolean allowsAmount(BigDecimal amount) {
        return amount.compareTo(minAmount) >= 0 && amount.compareTo(maxAmount) <= 0;
    }

    public boolean allowsTerm(int months) {
        return months >= minTermMonths && months <= maxTermMonths;
    }
}
