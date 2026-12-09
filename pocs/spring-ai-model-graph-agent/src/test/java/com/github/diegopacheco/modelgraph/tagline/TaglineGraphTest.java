package com.github.diegopacheco.modelgraph.tagline;

import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.checkpoint.CheckpointStore;
import org.springframework.ai.agent.checkpoint.FileCheckpointStore;
import org.springframework.ai.agent.checkpoint.InMemoryCheckpointStore;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.catchThrowableOfType;

class TaglineGraphTest {

    private static final Brief BRIEF = new Brief("Lumen desk lamp", "night owls");
    private static final String HYPE = "The best revolutionary lamp";
    private static final String GOOD = "Light that stays up with you";

    private static InteractionRequiredException pause(Agent<Brief, Tagline> agent) {
        return catchThrowableOfType(InteractionRequiredException.class, () -> agent.result(BRIEF));
    }

    @Test
    void rejectedDraftLoopsBackToTheModelWithTheGuardrailFeedback() {
        ScriptedChatModel model = new ScriptedChatModel(HYPE, GOOD);
        Agent<Brief, Tagline> agent = TaglineGraph.agent(model, new InMemoryCheckpointStore());

        Verdict verdict = (Verdict) pause(agent).getPayload();

        assertThat(verdict.draft().text()).isEqualTo(GOOD);
        assertThat(verdict.draft().attempt()).isEqualTo(2);
        assertThat(model.prompts().get(1).getContents())
                .contains("Your last tagline was rejected: it uses the banned word 'best'")
                .contains(HYPE);
        assertThat(model.prompts().getFirst().getSystemMessage().getText()).isEqualTo(TaglineGraph.INSTRUCTIONS);
    }

    @Test
    void afterThreeFailedDraftsTheHumanStillDecidesAndSeesTheProblems() {
        ScriptedChatModel model = new ScriptedChatModel(HYPE, HYPE, HYPE, GOOD);
        Agent<Brief, Tagline> agent = TaglineGraph.agent(model, new InMemoryCheckpointStore());

        Verdict verdict = (Verdict) pause(agent).getPayload();

        assertThat(model.prompts()).hasSize(TaglineRules.MAX_ATTEMPTS);
        assertThat(verdict.passed()).isFalse();
        assertThat(verdict.draft().attempt()).isEqualTo(3);
    }

    @Test
    void approvalResumesFromTheCheckpointWithoutCallingTheModelAgain() {
        ScriptedChatModel model = new ScriptedChatModel(GOOD);
        Agent<Brief, Tagline> agent = TaglineGraph.agent(model, new InMemoryCheckpointStore());
        InteractionRequiredException paused = pause(agent);

        Tagline tagline = agent.resumeResult(paused.getRunId(), new Approval(true, "ship it")).output();

        assertThat(tagline).isEqualTo(new Tagline("Lumen desk lamp", GOOD, 1, java.util.List.of(), true, "ship it"));
        assertThat(model.prompts()).hasSize(1);
    }

    @Test
    void rejectionIsPublishedAsNotApprovedWithTheReviewerComment() {
        Agent<Brief, Tagline> agent = TaglineGraph.agent(new ScriptedChatModel(GOOD), new InMemoryCheckpointStore());
        InteractionRequiredException paused = pause(agent);

        Tagline tagline = agent.resumeResult(paused.getRunId(), new Approval(false, "too soft")).output();

        assertThat(tagline.approved()).isFalse();
        assertThat(tagline.comment()).isEqualTo("too soft");
    }

    @Test
    void aFreshAgentAfterARestartResumesTheRunFromTheFileCheckpoint(@TempDir Path dir) {
        CheckpointStore store = new FileCheckpointStore(dir.toFile());
        InteractionRequiredException paused = pause(TaglineGraph.agent(new ScriptedChatModel(GOOD), store));
        ScriptedChatModel silentModel = new ScriptedChatModel();
        Agent<Brief, Tagline> restarted = TaglineGraph.agent(silentModel, new FileCheckpointStore(dir.toFile()));

        Tagline tagline = restarted.resumeResult(paused.getRunId(), new Approval(true, "ok")).output();

        assertThat(tagline.text()).isEqualTo(GOOD);
        assertThat(silentModel.prompts()).isEmpty();
    }
}
