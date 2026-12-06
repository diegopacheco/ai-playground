package com.github.diegopacheco.springaiagent.rebook;

public class NoRebookingFound extends RuntimeException {

    public NoRebookingFound(Disruption disruption) {
        super("No option reaches %s by %s".formatted(disruption.destination(), disruption.arriveBy()));
    }
}
