package com.github.diegopacheco.modelgraph.agentsdk;

import java.util.ArrayList;
import java.util.List;

public final class ClaudeCodeAgent extends CliAgent {
    public ClaudeCodeAgent(CommandRunner runner) { super(runner); }

    @Override
    protected List<String> command(String model, String prompt, List<String> args) {
        List<String> command = new ArrayList<>(List.of("claude", "-p", "--model", model));
        command.addAll(args);
        command.add(prompt);
        return command;
    }
}
