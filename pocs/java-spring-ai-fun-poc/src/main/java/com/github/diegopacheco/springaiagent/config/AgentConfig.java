package com.github.diegopacheco.springaiagent.config;

import java.io.IOException;
import java.nio.file.Files;

import com.github.diegopacheco.springaiagent.claude.ClaudeCliChatModel;
import com.github.diegopacheco.springaiagent.claude.ClaudeCliProperties;
import com.github.diegopacheco.springaiagent.claude.CliRunner;
import com.github.diegopacheco.springaiagent.claude.ProcessCliRunner;
import com.github.diegopacheco.springaiagent.rebook.TravelCatalog;

import org.springframework.ai.agent.checkpoint.CheckpointStore;
import org.springframework.ai.agent.checkpoint.InMemoryCheckpointStore;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class AgentConfig {

    @Bean
    CliRunner cliRunner(ClaudeCliProperties properties) throws IOException {
        return new ProcessCliRunner(properties.timeout(), Files.createTempDirectory("claude-cli"));
    }

    @Bean
    ChatModel chatModel(CliRunner cliRunner, ClaudeCliProperties properties) {
        return new ClaudeCliChatModel(cliRunner, properties);
    }

    @Bean
    CheckpointStore checkpointStore() {
        return new InMemoryCheckpointStore();
    }

    @Bean
    TravelCatalog travelCatalog() {
        return TravelCatalog.standard();
    }
}
