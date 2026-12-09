package com.github.diegopacheco.modelgraph.config;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import com.github.diegopacheco.modelgraph.agentsdk.ClaudeCodeAgent;
import com.github.diegopacheco.modelgraph.agentsdk.CommandRunner;
import com.github.diegopacheco.modelgraph.agentsdk.ProcessCommandRunner;
import com.github.diegopacheco.modelgraph.model.AgentCliProperties;
import com.github.diegopacheco.modelgraph.model.AgentSdkChatModel;
import com.github.diegopacheco.modelgraph.tagline.TaglineProperties;

import org.springframework.ai.agent.checkpoint.CheckpointStore;
import org.springframework.ai.agent.checkpoint.FileCheckpointStore;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class AgentConfig {

    @Bean
    CommandRunner commandRunner(AgentCliProperties properties) throws IOException {
        return new ProcessCommandRunner(properties.timeout(), Files.createTempDirectory("model-graph-cli"));
    }

    @Bean
    ChatModel chatModel(CommandRunner commandRunner, AgentCliProperties properties) {
        return new AgentSdkChatModel(new ClaudeCodeAgent(commandRunner), properties.model());
    }

    @Bean
    CheckpointStore checkpointStore(TaglineProperties properties) throws IOException {
        Path directory = Files.createDirectories(Path.of(properties.checkpointDir()));
        return new FileCheckpointStore(directory.toFile());
    }
}
