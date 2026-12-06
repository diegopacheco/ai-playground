package com.github.diegopacheco.springaiagent.claude;

import java.util.List;
import java.util.stream.Collectors;

import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;

final class Transcript {

    private Transcript() {
    }

    static String of(List<Message> messages) {
        List<Message> turns = messages.stream().filter(m -> m.getMessageType() != MessageType.SYSTEM).toList();
        if (turns.size() == 1) {
            return turns.getFirst().getText();
        }
        return turns.stream().map(m -> label(m.getMessageType()) + ": " + m.getText())
                .collect(Collectors.joining("\n\n"));
    }

    private static String label(MessageType type) {
        return switch (type) {
            case USER -> "User";
            case ASSISTANT -> "Assistant";
            case TOOL -> "Tool";
            case SYSTEM -> "System";
        };
    }
}
