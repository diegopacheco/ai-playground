package com.github.diegopacheco.modelgraph.agentsdk;

import java.nio.file.Path;
import java.time.Duration;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class ProcessCommandRunnerTest {

    @Test
    void runsInTheGivenEmptyDirectorySoNoProjectClaudeMdLeaksIn(@TempDir Path dir) throws Exception {
        String output = new ProcessCommandRunner(Duration.ofSeconds(5), dir).run(List.of("pwd"));

        assertThat(Path.of(output.trim()).toRealPath()).isEqualTo(dir.toRealPath());
    }

    @Test
    void nonZeroExitFailsLoudWithTheErrorOutput(@TempDir Path dir) {
        ProcessCommandRunner runner = new ProcessCommandRunner(Duration.ofSeconds(5), dir);

        assertThatThrownBy(() -> runner.run(List.of("sh", "-c", "echo not logged in >&2; exit 3")))
                .hasMessage("Command failed with exit code 3: not logged in");
    }

    @Test
    void timeoutAboveSixtySecondsIsRejected(@TempDir Path dir) {
        assertThatThrownBy(() -> new ProcessCommandRunner(Duration.ofSeconds(61), dir))
                .isInstanceOf(IllegalArgumentException.class);
    }
}
