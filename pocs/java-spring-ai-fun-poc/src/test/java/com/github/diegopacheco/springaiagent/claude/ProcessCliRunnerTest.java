package com.github.diegopacheco.springaiagent.claude;

import java.nio.file.Path;
import java.time.Duration;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class ProcessCliRunnerTest {

    @TempDir
    Path workDir;

    private ProcessCliRunner runner() {
        return new ProcessCliRunner(Duration.ofSeconds(5), workDir);
    }

    @Test
    void runsInsideTheWorkDirSoClaudeDoesNotPickUpProjectInstructions() {
        assertThat(runner().run(List.of("pwd"), "")).endsWith(workDir.getFileName().toString());
    }

    @Test
    void sendsThePromptOnStdinAndReturnsStdout() {
        assertThat(runner().run(List.of("cat"), "hello claude\n")).isEqualTo("hello claude");
    }

    @Test
    void keepsStderrOutOfTheAnswerBecauseClaudePrintsWarningsThere() {
        assertThat(runner().run(List.of("sh", "-c", "echo warning >&2; echo answer"), "")).isEqualTo("answer");
    }

    @Test
    void failsLoudWithStderrWhenTheCliExitsNonZero() {
        assertThatThrownBy(() -> runner().run(List.of("sh", "-c", "echo not logged in >&2; exit 3"), ""))
                .isInstanceOf(ClaudeCliException.class).hasMessageContaining("exited with 3").hasMessageContaining("not logged in");
    }

    @Test
    void killsAHangingCliAfterTheTimeout() {
        ProcessCliRunner quick = new ProcessCliRunner(Duration.ofMillis(300), workDir);

        assertThatThrownBy(() -> quick.run(List.of("sleep", "5"), "")).isInstanceOf(ClaudeCliException.class)
                .hasMessageContaining("timed out");
    }

    @Test
    void failsLoudWhenTheCliIsNotInstalled() {
        assertThatThrownBy(() -> runner().run(List.of("no-such-claude-binary"), "")).isInstanceOf(ClaudeCliException.class)
                .hasMessageContaining("could not run no-such-claude-binary");
    }
}
