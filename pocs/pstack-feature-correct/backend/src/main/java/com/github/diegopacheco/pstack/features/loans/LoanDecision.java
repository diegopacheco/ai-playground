package com.github.diegopacheco.pstack.features.loans;

public sealed interface LoanDecision {
    record Approved() implements LoanDecision {
    }

    record Rejected(String reason) implements LoanDecision {
    }
}
