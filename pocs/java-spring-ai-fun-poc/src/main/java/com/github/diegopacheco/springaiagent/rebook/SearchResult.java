package com.github.diegopacheco.springaiagent.rebook;

import java.util.List;

public record SearchResult(Disruption disruption, List<Option> options) {
}
