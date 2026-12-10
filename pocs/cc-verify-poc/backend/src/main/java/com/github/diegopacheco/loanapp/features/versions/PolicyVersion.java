package com.github.diegopacheco.loanapp.features.versions;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;

public record PolicyVersion(String version, String name, BigDecimal maxPaymentSharePercent, int approveFrom,
        int reviewFrom) {
    public PolicyVersion {
        if (maxPaymentSharePercent.signum() <= 0 || maxPaymentSharePercent.compareTo(BigDecimal.valueOf(100)) > 0
                || reviewFrom < 0 || reviewFrom >= approveFrom || approveFrom > 100) {
            throw new InvalidValue("policy " + version + " is not consistent");
        }
    }
}
