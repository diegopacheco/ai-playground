package com.github.diegopacheco.springaiagent.claude;

import java.util.List;
import java.util.Map;

import com.github.diegopacheco.springaiagent.logging.AppLogger;
import reactor.core.publisher.Flux;

import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.Prompt;

public final class ClaudeCliChatModel implements ChatModel {

    private static final AppLogger log = AppLogger.of(ClaudeCliChatModel.class);
    private static final String NO_MCP_SERVERS = "{\"mcpServers\":{}}";

    private final CliRunner runner;
    private final ClaudeCliProperties properties;

    public ClaudeCliChatModel(CliRunner runner, ClaudeCliProperties properties) {
        this.runner = runner;
        this.properties = properties;
    }

    @Override
    public ChatResponse call(Prompt prompt) {
        long start = System.nanoTime();
        String text = runner.run(command(prompt), Transcript.of(prompt.getInstructions()));
        log.info("claude cli call", Map.of("model", properties.model(), "millis", (System.nanoTime() - start) / 1_000_000));
        return new ChatResponse(List.of(new Generation(new AssistantMessage(text))));
    }

    @Override
    public Flux<ChatResponse> stream(Prompt prompt) {
        return Flux.defer(() -> Flux.just(call(prompt)));
    }

    List<String> command(Prompt prompt) {
        return List.of(properties.command(), "-p", "--model", properties.model(), "--output-format", "text",
                "--tools", "", "--no-session-persistence", "--strict-mcp-config", "--mcp-config", NO_MCP_SERVERS,
                "--setting-sources", "project", "--system-prompt", system(prompt));
    }

    private String system(Prompt prompt) {
        String text = prompt.getSystemMessage().getText();
        return text == null || text.isBlank() ? properties.defaultSystem() : text;
    }
}
