package com.github.diegopacheco.springaiagent.rebook;

import java.time.LocalTime;

public record Disruption(String flight, String destination, LocalTime arriveBy) {
}
