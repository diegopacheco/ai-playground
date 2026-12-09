package com.github.diegopacheco.modelgraph.tagline;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties("tagline")
public record TaglineProperties(String checkpointDir) {
}
