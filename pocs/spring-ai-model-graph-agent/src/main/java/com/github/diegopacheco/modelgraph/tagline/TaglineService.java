package com.github.diegopacheco.modelgraph.tagline;

import java.util.Map;

import com.github.diegopacheco.modelgraph.logging.AppLogger;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.checkpoint.CheckpointStore;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.stereotype.Service;

@Service
public class TaglineService {

    private static final AppLogger log = AppLogger.of(TaglineService.class);

    private final Agent<Brief, Tagline> agent;

    public TaglineService(ChatModel chatModel, CheckpointStore checkpointStore) {
        this.agent = TaglineGraph.agent(chatModel, checkpointStore);
    }

    public PendingApproval draft(Brief brief) {
        try {
            agent.result(brief);
        } catch (InteractionRequiredException e) {
            Verdict verdict = (Verdict) e.getPayload();
            log.info("tagline waiting for approval", Map.of("runId", e.getRunId().runId(), "attempts", verdict.draft().attempt()));
            return new PendingApproval(e.getRunId().sessionId(), e.getRunId().runId(), verdict.draft().text(),
                    verdict.draft().attempt(), verdict.problems());
        }
        throw new IllegalStateException("the tagline run ended without asking for approval");
    }

    public Tagline decide(String sessionId, String runId, Approval approval) {
        return agent.resumeResult(new RunIdentification(sessionId, runId), approval).output();
    }
}
