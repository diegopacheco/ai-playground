package com.github.diegopacheco.loanapp.features.applications;

import java.math.BigDecimal;

sealed interface Decision permits Decision.Approved, Decision.NeedsReview, Decision.Declined {
    BigDecimal monthlyPayment();

    String reason();

    record Approved(BigDecimal monthlyPayment, String reason) implements Decision {
    }

    record NeedsReview(BigDecimal monthlyPayment, String reason) implements Decision {
    }

    record Declined(BigDecimal monthlyPayment, String reason) implements Decision {
    }
}
