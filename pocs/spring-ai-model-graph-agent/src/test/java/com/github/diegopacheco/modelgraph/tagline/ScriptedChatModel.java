package com.github.diegopacheco.modelgraph.tagline;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;

import reactor.core.publisher.Flux;

import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.Prompt;

final class ScriptedChatModel implements ChatModel {

    private final Deque<String> replies;
    private final List<Prompt> prompts = new ArrayList<>();

    ScriptedChatModel(String... replies) {
        this.replies = new ArrayDeque<>(List.of(replies));
    }

    @Override
    public synchronized ChatResponse call(Prompt prompt) {
        if (replies.isEmpty()) throw new IllegalStateException("the model was called more times than scripted");
        prompts.add(prompt);
        return new ChatResponse(List.of(new Generation(new AssistantMessage(replies.pop()))));
    }

    @Override
    public Flux<ChatResponse> stream(Prompt prompt) {
        return Flux.defer(() -> Flux.just(call(prompt)));
    }

    synchronized List<Prompt> prompts() {
        return List.copyOf(prompts);
    }
}
