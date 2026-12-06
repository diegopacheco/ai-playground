package com.github.diegopacheco.springaiagent.rebook;

import java.time.LocalTime;

public record Option(Mode mode, String carrier, String route, String destination, LocalTime arrival) {

    boolean reaches(Disruption disruption) {
        return destination.equalsIgnoreCase(disruption.destination().strip()) && !arrival.isAfter(disruption.arriveBy());
    }
}
