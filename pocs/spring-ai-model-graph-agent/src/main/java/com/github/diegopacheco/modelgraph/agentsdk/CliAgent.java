package com.github.diegopacheco.modelgraph.agentsdk;

import java.util.List;

abstract class CliAgent implements Agent {
    private final CommandRunner runner;

    protected CliAgent(CommandRunner runner) {
        this.runner = runner;
    }

    protected abstract List<String> command(String model, String prompt, List<String> args);

    @Override
    public String call(String model, String prompt, List<String> args) {
        if (model == null || model.isBlank()) throw new IllegalArgumentException("model is required");
        if (prompt == null || prompt.isBlank()) throw new IllegalArgumentException("prompt is required");
        return runner.run(command(model, prompt, args == null ? List.of() : List.copyOf(args)));
    }
}
