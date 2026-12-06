package com.github.diegopacheco.springaiagent.rebook;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.stereotype.Service;

@Service
public class RebookingService {

    private final Agent<String, Rebooking> agent;

    public RebookingService(ChatModel chatModel, TravelCatalog catalog) {
        this.agent = RebookingGraph.agent(chatModel, catalog);
    }

    public Rebooking rebook(String message) {
        return agent.result(message).output();
    }
}
