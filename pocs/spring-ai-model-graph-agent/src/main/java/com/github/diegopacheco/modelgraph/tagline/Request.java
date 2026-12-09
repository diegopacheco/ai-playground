package com.github.diegopacheco.modelgraph.tagline;

import java.util.List;

public record Request(Brief brief, List<String> feedback, int attempt) {

    static Request first(Brief brief) {
        return new Request(brief, List.of(), 0);
    }

    String prompt() {
        String ask = "Write one tagline for " + brief.product() + " aimed at " + brief.audience() + ". "
                + "At most " + TaglineRules.MAX_WORDS + " words. Reply with the tagline only.";
        return feedback.isEmpty() ? ask : "Your last tagline was rejected: " + String.join("; ", feedback) + ". " + ask;
    }
}
