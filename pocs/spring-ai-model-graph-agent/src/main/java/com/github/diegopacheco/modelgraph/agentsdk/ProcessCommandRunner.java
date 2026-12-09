package com.github.diegopacheco.modelgraph.agentsdk;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

public final class ProcessCommandRunner implements CommandRunner {
    private final Duration timeout;
    private final Path directory;

    public ProcessCommandRunner(Duration timeout, Path directory) {
        if (timeout.isNegative() || timeout.isZero() || timeout.compareTo(Duration.ofSeconds(60)) > 0) {
            throw new IllegalArgumentException("timeout must be between 1 nanosecond and 60 seconds");
        }
        this.timeout = timeout;
        this.directory = directory;
    }

    static String commandPath(String command) {
        String home = System.getProperty("user.home");
        Set<String> paths = new LinkedHashSet<>();
        if (command.contains(File.separator)) {
            Path parent = Path.of(command).getParent();
            if (parent != null) paths.add(parent.toString());
        }
        paths.add(home + "/.local/bin");
        paths.add(home + "/.bun/bin");
        paths.add("/opt/homebrew/bin");
        paths.add("/usr/local/bin");
        File[] versions = new File(home + "/.nvm/versions/node").listFiles(File::isDirectory);
        if (versions != null) {
            List<File> sorted = new ArrayList<>(Arrays.asList(versions));
            sorted.sort(Comparator.comparing(File::getName).reversed());
            for (File version : sorted) paths.add(new File(version, "bin").toString());
        }
        String inherited = System.getenv("PATH");
        if (inherited != null) paths.addAll(Arrays.asList(inherited.split(File.pathSeparator)));
        paths.removeIf(String::isBlank);
        return String.join(File.pathSeparator, paths);
    }

    @Override
    public String run(List<String> command) {
        try {
            ProcessBuilder builder = new ProcessBuilder(command).directory(directory.toFile());
            builder.environment().put("PATH", commandPath(command.getFirst()));
            Process process = builder.start();
            process.getOutputStream().close();
            FutureTask<String> outputTask = new FutureTask<>(() -> new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8));
            FutureTask<String> errorTask = new FutureTask<>(() -> new String(process.getErrorStream().readAllBytes(), StandardCharsets.UTF_8));
            Thread.ofVirtual().start(outputTask);
            Thread.ofVirtual().start(errorTask);
            boolean completed = process.waitFor(timeout.toNanos(), TimeUnit.NANOSECONDS);
            if (!completed) {
                process.destroyForcibly();
                throw new IllegalStateException("Command timed out after " + timeout.toSeconds() + " seconds");
            }
            String output = outputTask.get(5, TimeUnit.SECONDS);
            String errors = errorTask.get(5, TimeUnit.SECONDS);
            int exitCode = process.exitValue();
            if (exitCode != 0) {
                throw new IllegalStateException("Command failed with exit code " + exitCode + ": " + (errors.isBlank() ? output.trim() : errors.trim()));
            }
            return output;
        } catch (IOException e) {
            throw new IllegalStateException("Unable to start " + command.getFirst(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Command interrupted", e);
        } catch (TimeoutException e) {
            throw new IllegalStateException("Unable to finish reading command output", e);
        } catch (ExecutionException e) {
            throw new IllegalStateException("Unable to read command output", e.getCause());
        }
    }
}
