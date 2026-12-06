package com.github.diegopacheco.springaiagent.haiku;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.InteractionRequiredException;
import org.springframework.ai.agent.RunIdentification;
import org.springframework.ai.agent.checkpoint.CheckpointFeature;
import org.springframework.ai.agent.checkpoint.CheckpointStore;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;
import org.springframework.stereotype.Service;

@Service
public class HaikuService {

    private final Agent<String, Review> agent;

    public HaikuService(ChatModel chatModel, CheckpointStore checkpointStore) {
        Node<String, AssistantMessage> draft = AgentNodes.callModel("draft");
        Node<String, Review> approve = AgentNodes.interrupt("approve", String.class, Review.class, haiku -> haiku);
        Graph<String, Review> graph = Graph.sequence().inputType(String.class)
                .transform(topic -> "Write a haiku about " + topic + ". Reply with the haiku only.")
                .then(draft).transform(AssistantMessage::getText).then(approve).build();
        this.agent = ModelGraphAgent.builder(graph, chatModel).instructions("You are a poet.")
                .enable(new CheckpointFeature(checkpointStore)).build();
    }

    public AwaitingApproval draft(String topic) {
        try {
            agent.result(topic);
        } catch (InteractionRequiredException e) {
            return new AwaitingApproval(e.getRunId().sessionId(), e.getRunId().runId(), String.valueOf(e.getPayload()));
        }
        throw new IllegalStateException("the haiku run ended without asking for approval");
    }

    public Review review(String sessionId, String runId, Review review) {
        return agent.resumeResult(new RunIdentification(sessionId, runId), review).output();
    }
}
