package com.github.diegopacheco.springaiagent.claude;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;

public final class ProcessCliRunner implements CliRunner {

    private final Duration timeout;
    private final Path workDir;

    public ProcessCliRunner(Duration timeout, Path workDir) {
        this.timeout = timeout;
        this.workDir = workDir;
    }

    @Override
    public String run(List<String> command, String input) {
        try {
            Process process = new ProcessBuilder(command).directory(workDir.toFile()).start();
            FutureTask<String> stdout = drain(process.getInputStream());
            FutureTask<String> stderr = drain(process.getErrorStream());
            write(process.getOutputStream(), input);
            if (!process.waitFor(timeout.toMillis(), TimeUnit.MILLISECONDS)) {
                process.destroyForcibly();
                throw new ClaudeCliException("%s timed out after %s".formatted(command.getFirst(), timeout));
            }
            if (process.exitValue() != 0) {
                throw new ClaudeCliException("%s exited with %d: %s".formatted(command.getFirst(), process.exitValue(),
                        stderr.get().strip()));
            }
            return stdout.get().strip();
        } catch (IOException | ExecutionException e) {
            throw new ClaudeCliException("could not run " + command.getFirst(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new ClaudeCliException("interrupted while running " + command.getFirst(), e);
        }
    }

    private static FutureTask<String> drain(InputStream stream) {
        FutureTask<String> task = new FutureTask<>(() -> new String(stream.readAllBytes(), StandardCharsets.UTF_8));
        Thread.ofVirtual().start(task);
        return task;
    }

    private static void write(OutputStream stdin, String input) throws IOException {
        try (stdin) {
            stdin.write(input.getBytes(StandardCharsets.UTF_8));
        }
    }
}
