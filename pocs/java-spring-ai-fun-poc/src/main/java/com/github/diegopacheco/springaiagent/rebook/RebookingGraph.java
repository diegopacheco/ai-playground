package com.github.diegopacheco.springaiagent.rebook;

import java.util.Arrays;
import java.util.List;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.SelectionPolicy;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.agent.graph.GraphAgent;
import org.springframework.ai.agent.graph.builtins.AgentNodes;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.graph.Graph;
import org.springframework.ai.graph.Node;

public final class RebookingGraph {

    private static final String TRIAGE = """
            You read a passenger message about a cancelled flight.
            flight is the flight number. destination is the city name only.
            arriveBy is the latest local arrival time in 24h HH:mm:ss, midnight means 23:59:00.
            """;

    private RebookingGraph() {
    }

    public static Agent<String, Rebooking> agent(ChatModel chatModel, TravelCatalog catalog) {
        Agent<String, Disruption> triage = ChatClientAgent.of(ChatClient.builder(chatModel).defaultSystem(TRIAGE).build(),
                Disruption.class);
        List<Node<Disruption, SearchResult>> searches = Arrays.stream(Mode.values()).map(m -> search(m, catalog)).toList();
        Node<Disruption, Rebooking> rebook = AgentNodes.parallel("rebook", searches, SelectionPolicy.<SearchResult>all(),
                Rebooking::from, Rebooking.class);
        Graph<String, Rebooking> graph = Graph.sequence(AgentNodes.subAgent("triage", triage)).then(rebook).build();
        return GraphAgent.builder(graph).build();
    }

    private static Node<Disruption, SearchResult> search(Mode mode, TravelCatalog catalog) {
        return AgentNodes.builder(mode.name().toLowerCase()).inputType(Disruption.class).outputType(SearchResult.class)
                .action(d -> new SearchResult(d, catalog.search(mode, d))).build();
    }
}
