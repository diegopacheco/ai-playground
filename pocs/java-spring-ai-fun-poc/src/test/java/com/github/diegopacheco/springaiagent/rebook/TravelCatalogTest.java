package com.github.diegopacheco.springaiagent.rebook;

import java.time.LocalTime;

import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;

class TravelCatalogTest {

    private final TravelCatalog catalog = TravelCatalog.standard();

    @Test
    void matchesTheCityWhateverItsCaseBecauseTheModelWritesItFreely() {
        Disruption disruption = new Disruption("AF1234", " montreal ", LocalTime.of(23, 59));

        assertThat(catalog.search(Mode.FLIGHTS, disruption)).extracting(Option::route).containsExactly("CDG to YUL AF346");
    }

    @Test
    void dropsOptionsLandingAfterTheDeadline() {
        Disruption disruption = new Disruption("AF1234", "Montreal", LocalTime.of(23, 0));

        assertThat(catalog.search(Mode.FLIGHTS, disruption)).isEmpty();
        assertThat(catalog.search(Mode.RAIL, disruption)).isEmpty();
        assertThat(catalog.search(Mode.PARTNERS, disruption)).extracting(Option::carrier).containsExactly("Air Canada");
    }

    @Test
    void keepsAnOptionLandingExactlyAtTheDeadline() {
        Disruption disruption = new Disruption("AF1234", "Montreal", LocalTime.of(23, 55));

        assertThat(catalog.search(Mode.RAIL, disruption)).hasSize(1);
    }
}
