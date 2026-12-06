package com.github.diegopacheco.springaiagent.claude;

import java.time.Duration;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties("claude.cli")
public record ClaudeCliProperties(String command, String model, Duration timeout, String defaultSystem) {
}
