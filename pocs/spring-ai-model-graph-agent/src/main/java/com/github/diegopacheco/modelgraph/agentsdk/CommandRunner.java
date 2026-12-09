package com.github.diegopacheco.modelgraph.agentsdk;

import java.util.List;

@FunctionalInterface
public interface CommandRunner {
    String run(List<String> command);
}
