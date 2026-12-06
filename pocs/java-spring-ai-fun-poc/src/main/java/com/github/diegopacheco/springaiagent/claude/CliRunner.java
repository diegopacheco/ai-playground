package com.github.diegopacheco.springaiagent.claude;

import java.util.List;

public interface CliRunner {

    String run(List<String> command, String input);
}
