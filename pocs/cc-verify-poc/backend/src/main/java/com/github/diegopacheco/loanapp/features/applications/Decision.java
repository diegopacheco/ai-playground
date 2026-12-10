package com.github.diegopacheco.loanapp.features.applications;

sealed interface Decision permits Decision.Approved, Decision.NeedsReview, Decision.Declined {
    Assessment assessment();

    String reason();

    record Approved(Assessment assessment, String reason) implements Decision {
    }

    record NeedsReview(Assessment assessment, String reason) implements Decision {
    }

    record Declined(Assessment assessment, String reason) implements Decision {
    }
}
