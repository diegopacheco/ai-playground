package com.github.diegopacheco.modelgraph.model;

import java.util.ArrayList;
import java.util.List;

import com.github.diegopacheco.modelgraph.agentsdk.ClaudeCodeAgent;
import org.junit.jupiter.api.Test;

import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.prompt.Prompt;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class AgentSdkChatModelTest {

    @Test
    void callsClaudeIsolatedFromLocalToolsAndMcpWithTheAgentInstructionsAsSystemPrompt() {
        List<List<String>> calls = new ArrayList<>();
        AgentSdkChatModel model = new AgentSdkChatModel(new ClaudeCodeAgent(command -> {
            calls.add(command);
            return "  Light that stays up with you\n";
        }), "haiku");

        String text = model.call(new Prompt(List.of(new SystemMessage("You are a copywriter."), new UserMessage("Write one"))))
                .getResult().getOutput().getText();

        List<String> command = calls.getFirst();
        assertThat(text).isEqualTo("Light that stays up with you");
        assertThat(command.subList(0, 4)).containsExactly("claude", "-p", "--model", "haiku");
        assertThat(command).containsSubsequence("--tools", "").containsSubsequence("--mcp-config", "{\"mcpServers\":{}}")
                .containsSubsequence("--system-prompt", "You are a copywriter.").contains("--no-session-persistence");
        assertThat(command.getLast()).isEqualTo("Write one");
    }

    @Test
    void aRetryConversationIsSentAsALabelledTranscriptSoTheModelSeesItsLastAnswer() {
        List<String> prompts = new ArrayList<>();
        AgentSdkChatModel model = new AgentSdkChatModel(new ClaudeCodeAgent(command -> {
            prompts.add(command.getLast());
            return "ok";
        }), "haiku");

        model.call(new Prompt(List.of(new SystemMessage("s"), new UserMessage("first"), new AssistantMessage("draft"),
                new UserMessage("again"))));

        assertThat(prompts.getFirst()).isEqualTo("User: first\n\nAssistant: draft\n\nUser: again");
    }

    @Test
    void cliFailureBecomesAModelCallFailedSoTheApiAnswersBadGateway() {
        AgentSdkChatModel model = new AgentSdkChatModel(new ClaudeCodeAgent(command -> {
            throw new IllegalStateException("Command failed with exit code 1: not logged in");
        }), "haiku");

        assertThatThrownBy(() -> model.call(new Prompt(List.of(new SystemMessage("s"), new UserMessage("hi")))))
                .isInstanceOf(ModelCallFailed.class).hasMessageContaining("not logged in");
    }
}
