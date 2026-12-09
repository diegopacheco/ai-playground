package com.github.diegopacheco.modelgraph.agentsdk;

import java.util.List;

public interface Agent {
    String call(String model, String prompt, List<String> args);
}
