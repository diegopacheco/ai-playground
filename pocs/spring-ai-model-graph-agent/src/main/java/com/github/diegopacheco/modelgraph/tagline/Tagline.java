package com.github.diegopacheco.modelgraph.tagline;

import java.util.List;

public record Tagline(String product, String text, int attempts, List<String> problems, boolean approved, String comment) {

    static Tagline of(Verdict verdict, Approval approval) {
        Draft draft = verdict.draft();
        return new Tagline(draft.brief().product(), draft.text(), draft.attempt(), verdict.problems(),
                approval.approved(), approval.comment());
    }
}
