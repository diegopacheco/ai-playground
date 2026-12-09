package com.github.diegopacheco.modelgraph.tagline;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.checkpoint.CheckpointFeature;
import org.springframework.ai.agent.checkpoint.CheckpointStore;
import org.springframework.ai.agent.graph.ModelGraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.agent.serialization.SerializableStorage.Key;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

public final class TaglineGraph {

    static final String INSTRUCTIONS = "You are a copywriter. You write short, concrete product taglines.";
    static final Key<Verdict> VERDICT = Key.of("verdict", Verdict.class);

    private TaglineGraph() {
    }

    public static Agent<Brief, Tagline> agent(ChatModel chatModel, CheckpointStore checkpointStore) {
        return ModelGraphAgent.builder(graph(), chatModel).instructions(INSTRUCTIONS)
                .enable(new CheckpointFeature(checkpointStore)).build();
    }

    static Graph<Brief, Tagline> graph() {
        Node<Request, Draft> draft = AgentNodes.builder("draft").inputType(Request.class).outputType(Draft.class)
                .actionWithModel((request, ctx) -> new Draft(request.brief(),
                        ctx.call(new UserMessage(request.prompt())).getText().strip(), request.attempt() + 1))
                .build();
        Node<Draft, Verdict> check = AgentNodes.builder("check").inputType(Draft.class).outputType(Verdict.class)
                .action((candidate, ctx) -> {
                    Verdict verdict = TaglineRules.check(candidate);
                    ctx.getStorage().set(VERDICT, verdict);
                    return verdict;
                }).build();
        Node<Verdict, Approval> approve = AgentNodes.interrupt("approve", Verdict.class, Approval.class, v -> v);
        Node<Approval, Tagline> publish = AgentNodes.builder("publish").inputType(Approval.class)
                .outputType(Tagline.class)
                .action((approval, ctx) -> Tagline.of(ctx.getStorage().get(VERDICT), approval)).build();
        return Graph.builder().inputType(Brief.class).outputType(Tagline.class).build(g -> g
                .transformingEdge(g.start, draft, Request::first)
                .edge(draft, check)
                .edge(check, draft, Verdict::shouldRetry, Verdict::retry)
                .edge(check, approve)
                .edge(approve, publish)
                .edge(publish, g.end));
    }
}
