package com.github.diegopacheco.springaiagent.chat;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.chatclient.ChatClientAgent;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.stereotype.Service;

@Service
public class ChatAgentService {

    private static final String INSTRUCTIONS = "You are a concise assistant. Answer in at most 3 sentences.";

    private final Agent<String, String> agent;

    public ChatAgentService(ChatModel chatModel) {
        this.agent = ChatClientAgent.of(ChatClient.builder(chatModel).defaultSystem(INSTRUCTIONS).build());
    }

    public String ask(String question) {
        return agent.result(question).output();
    }
}
