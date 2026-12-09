package com.github.diegopacheco.modelgraph.tagline;

import java.util.List;

public record Verdict(Draft draft, List<String> problems) {

    public boolean passed() {
        return problems.isEmpty();
    }

    boolean shouldRetry() {
        return !passed() && draft.attempt() < TaglineRules.MAX_ATTEMPTS;
    }

    Request retry() {
        return new Request(draft.brief(), problems, draft.attempt());
    }
}
