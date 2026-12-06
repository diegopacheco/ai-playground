package com.github.diegopacheco.springaiagent.claude;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.Prompt;

import static org.assertj.core.api.Assertions.assertThat;

class ClaudeCliChatModelTest {

    private final List<List<String>> commands = new ArrayList<>();
    private final List<String> inputs = new ArrayList<>();
    private final CliRunner runner = (command, input) -> {
        commands.add(command);
        inputs.add(input);
        return "pong";
    };
    private final ClaudeCliChatModel model = new ClaudeCliChatModel(runner,
            new ClaudeCliProperties("claude", "haiku", Duration.ofSeconds(5), "default system"));

    @Test
    void callsClaudeInPrintModeWithNoToolsNoMcpAndNoUserSettingsSoTheCliIsAPureModel() {
        ChatResponse response = model.call(new Prompt(List.of(new SystemMessage("You are a poet."), new UserMessage("ping"))));

        assertThat(response.getResult().getOutput().getText()).isEqualTo("pong");
        assertThat(commands.getFirst()).containsExactly("claude", "-p", "--model", "haiku", "--output-format", "text",
                "--tools", "", "--no-session-persistence", "--strict-mcp-config", "--mcp-config", "{\"mcpServers\":{}}",
                "--setting-sources", "project", "--system-prompt", "You are a poet.");
        assertThat(inputs.getFirst()).isEqualTo("ping");
    }

    @Test
    void usesTheDefaultSystemPromptWhenTheAgentGivesNone() {
        model.call(new Prompt(new UserMessage("ping")));

        assertThat(commands.getFirst()).endsWith("--system-prompt", "default system");
    }

    @Test
    void streamAnswersWithOneChunkBecauseAgentsCallStreamAndTheCliIsNotStreamed() {
        List<ChatResponse> chunks = model.stream(new Prompt(new UserMessage("ping"))).collectList().block();

        assertThat(chunks).hasSize(1);
        assertThat(chunks.getFirst().getResult().getOutput().getText()).isEqualTo("pong");
    }

    @Test
    void streamDoesNotRunTheCliUntilSubscribed() {
        model.stream(new Prompt(new UserMessage("ping")));

        assertThat(commands).isEmpty();
    }
}
