package com.github.diegopacheco.springaiagent.web;

public record TopicRequest(String topic) {

    public TopicRequest {
        if (topic == null || topic.isBlank()) {
            throw new IllegalArgumentException("topic must not be blank");
        }
    }
}
