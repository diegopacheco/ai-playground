package com.github.diegopacheco.springaiagent.rebook;

import java.time.LocalTime;
import java.util.Comparator;
import java.util.List;

public final class TravelCatalog {

    private final List<Option> options;

    public TravelCatalog(List<Option> options) {
        this.options = List.copyOf(options);
    }

    public static TravelCatalog standard() {
        return new TravelCatalog(List.of(
                new Option(Mode.FLIGHTS, "Air France", "CDG to YUL AF346", "Montreal", LocalTime.of(23, 40)),
                new Option(Mode.FLIGHTS, "Air France", "CDG to YYZ AF356", "Toronto", LocalTime.of(18, 5)),
                new Option(Mode.PARTNERS, "Air Canada", "CDG to YUL AC871", "Montreal", LocalTime.of(21, 15)),
                new Option(Mode.PARTNERS, "Delta", "CDG to JFK DL263", "New York", LocalTime.of(14, 30)),
                new Option(Mode.RAIL, "Via Rail", "YYZ to Montreal 668", "Montreal", LocalTime.of(23, 55)),
                new Option(Mode.RAIL, "Amtrak", "Boston to New York 2153", "New York", LocalTime.of(12, 10))));
    }

    public List<Option> search(Mode mode, Disruption disruption) {
        return options.stream().filter(o -> o.mode() == mode && o.reaches(disruption))
                .sorted(Comparator.comparing(Option::arrival)).toList();
    }
}
