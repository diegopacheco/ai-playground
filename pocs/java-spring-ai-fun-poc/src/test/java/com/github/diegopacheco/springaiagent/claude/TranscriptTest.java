package com.github.diegopacheco.springaiagent.claude;

import java.util.List;

import org.junit.jupiter.api.Test;

import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;

import static org.assertj.core.api.Assertions.assertThat;

class TranscriptTest {

    @Test
    void singleTurnIsSentAsIsSoClaudeSeesThePlainQuestion() {
        String text = Transcript.of(List.of(new SystemMessage("be nice"), new UserMessage("Hi")));

        assertThat(text).isEqualTo("Hi");
    }

    @Test
    void multiTurnKeepsSpeakerOrderAndLeavesTheSystemPromptToItsOwnFlag() {
        String text = Transcript.of(List.of(new SystemMessage("be nice"), new UserMessage("Hi"),
                new AssistantMessage("Hello"), new UserMessage("How are you?")));

        assertThat(text).isEqualTo("User: Hi\n\nAssistant: Hello\n\nUser: How are you?").doesNotContain("be nice");
    }
}
