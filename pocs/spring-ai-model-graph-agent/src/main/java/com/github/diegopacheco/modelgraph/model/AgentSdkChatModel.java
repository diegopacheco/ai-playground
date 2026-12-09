package com.github.diegopacheco.modelgraph.model;

import java.util.List;
import java.util.Map;

import com.github.diegopacheco.modelgraph.agentsdk.Agent;
import com.github.diegopacheco.modelgraph.logging.AppLogger;
import reactor.core.publisher.Flux;

import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.Prompt;

public final class AgentSdkChatModel implements ChatModel {

    private static final AppLogger log = AppLogger.of(AgentSdkChatModel.class);
    private static final String NO_MCP_SERVERS = "{\"mcpServers\":{}}";

    private final Agent agent;
    private final String model;

    public AgentSdkChatModel(Agent agent, String model) {
        this.agent = agent;
        this.model = model;
    }

    @Override
    public ChatResponse call(Prompt prompt) {
        long start = System.nanoTime();
        String text;
        try {
            text = agent.call(model, Transcript.of(prompt.getInstructions()), args(prompt));
        } catch (IllegalStateException e) {
            throw new ModelCallFailed(e.getMessage(), e);
        }
        log.info("model call", Map.of("model", model, "millis", (System.nanoTime() - start) / 1_000_000));
        return new ChatResponse(List.of(new Generation(new AssistantMessage(text.trim()))));
    }

    @Override
    public Flux<ChatResponse> stream(Prompt prompt) {
        return Flux.defer(() -> Flux.just(call(prompt)));
    }

    private static List<String> args(Prompt prompt) {
        return List.of("--output-format", "text", "--tools", "", "--no-session-persistence", "--strict-mcp-config",
                "--mcp-config", NO_MCP_SERVERS, "--setting-sources", "project", "--system-prompt",
                prompt.getSystemMessage().getText());
    }
}
