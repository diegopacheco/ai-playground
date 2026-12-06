package com.github.diegopacheco.springaiagent.rebook;

import java.util.Comparator;
import java.util.List;
import java.util.Objects;

public record Rebooking(Disruption disruption, Option best, List<Option> alternatives) {

    static Rebooking from(List<SearchResult> results) {
        List<SearchResult> found = results.stream().filter(Objects::nonNull).toList();
        Disruption disruption = found.getFirst().disruption();
        List<Option> options = found.stream().flatMap(r -> r.options().stream())
                .sorted(Comparator.comparing(Option::arrival)).toList();
        if (options.isEmpty()) {
            throw new NoRebookingFound(disruption);
        }
        return new Rebooking(disruption, options.getFirst(), options.subList(1, options.size()));
    }
}
