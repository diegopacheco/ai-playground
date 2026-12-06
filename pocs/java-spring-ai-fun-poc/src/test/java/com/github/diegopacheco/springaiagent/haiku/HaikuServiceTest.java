package com.github.diegopacheco.springaiagent.haiku;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.checkpoint.InMemoryCheckpointStore;
import org.springframework.ai.agent.test.ScriptedChatModel;

import static org.assertj.core.api.Assertions.assertThat;

class HaikuServiceTest {

    private static final String HAIKU = "Beans bloom in springtime";

    @Test
    void pausesForAHumanWithTheDraftThenResumesWithoutAskingTheModelAgain() {
        ScriptedChatModel model = new ScriptedChatModel().reply(HAIKU);
        InMemoryCheckpointStore store = new InMemoryCheckpointStore();

        AwaitingApproval waiting = new HaikuService(model, store).draft("java");
        Review review = new HaikuService(model, store).review(waiting.sessionId(), waiting.runId(), new Review(true, "ship it"));

        assertThat(waiting.haiku()).isEqualTo(HAIKU);
        assertThat(model.lastPrompt().getUserMessage().getText()).isEqualTo("Write a haiku about java. Reply with the haiku only.");
        assertThat(model.lastPrompt().getSystemMessage().getText()).isEqualTo("You are a poet.");
        assertThat(review).isEqualTo(new Review(true, "ship it"));
        assertThat(model.getPrompts()).hasSize(1);
    }
}
