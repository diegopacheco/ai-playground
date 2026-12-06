package com.github.diegopacheco.springaiagent.web;

public record MessageRequest(String message) {

    public MessageRequest {
        if (message == null || message.isBlank()) {
            throw new IllegalArgumentException("message must not be blank");
        }
    }
}
