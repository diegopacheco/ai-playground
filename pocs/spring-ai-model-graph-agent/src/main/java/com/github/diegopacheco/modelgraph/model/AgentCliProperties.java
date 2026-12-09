package com.github.diegopacheco.modelgraph.model;

import java.time.Duration;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties("agent.cli")
public record AgentCliProperties(String model, Duration timeout) {
}
