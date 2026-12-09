package com.github.diegopacheco.modelgraph.tagline;

import java.util.List;

public record PendingApproval(String sessionId, String runId, String tagline, int attempts, List<String> problems) {
}
