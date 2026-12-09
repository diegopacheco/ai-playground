package com.github.diegopacheco.modelgraph.web;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

import com.github.diegopacheco.modelgraph.agentsdk.CommandRunner;
import org.junit.jupiter.api.Test;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.context.TestConfiguration;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Primary;
import org.springframework.core.env.Environment;

import static org.assertj.core.api.Assertions.assertThat;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT,
        properties = "tagline.checkpoint-dir=target/it-checkpoints")
class TaglineApiIT {

    @TestConfiguration
    static class FakeClaude {

        @Bean
        @Primary
        CommandRunner fakeCommandRunner() {
            return command -> {
                String prompt = command.getLast();
                if (prompt.contains("Boom")) throw new IllegalStateException("Command failed with exit code 1: not logged in");
                return prompt.contains("rejected") ? "Light that stays up with you" : "The best lamp ever made";
            };
        }
    }

    @Autowired
    private Environment environment;

    private final HttpClient http = HttpClient.newHttpClient();

    @Test
    void draftLoopsPastTheGuardrailThenWaitsForTheHumanAndPublishesTheDecision() throws Exception {
        HttpResponse<String> draft = post("/api/taglines", "{\"product\":\"Lumen\",\"audience\":\"night owls\"}", "abc-1");
        String sessionId = field(draft.body(), "sessionId");
        String runId = field(draft.body(), "runId");

        HttpResponse<String> decision = post("/api/taglines/" + sessionId + "/" + runId + "/decision",
                "{\"approved\":true,\"comment\":\"ship it\"}", "abc-2");

        assertThat(draft.statusCode()).isEqualTo(200);
        assertThat(draft.body()).contains("\"tagline\":\"Light that stays up with you\"", "\"attempts\":2", "\"problems\":[]");
        assertThat(draft.headers().firstValue("X-Correlation-Id")).hasValue("abc-1");
        assertThat(decision.body()).isEqualTo("{\"product\":\"Lumen\",\"text\":\"Light that stays up with you\","
                + "\"attempts\":2,\"problems\":[],\"approved\":true,\"comment\":\"ship it\"}");
    }

    @Test
    void blankProductIsRejectedBeforeAnyModelCall() throws Exception {
        HttpResponse<String> response = post("/api/taglines", "{\"product\":\" \",\"audience\":\"x\"}", "x");

        assertThat(response.statusCode()).isEqualTo(400);
        assertThat(response.body()).contains("product must not be blank");
    }

    @Test
    void cliFailureIsABadGatewayWithTheCliMessage() throws Exception {
        HttpResponse<String> response = post("/api/taglines", "{\"product\":\"Boom\",\"audience\":\"x\"}", "x");

        assertThat(response.statusCode()).isEqualTo(502);
        assertThat(response.body()).contains("not logged in");
    }

    private HttpResponse<String> post(String path, String json, String correlationId) throws Exception {
        String port = environment.getProperty("local.server.port");
        HttpRequest request = HttpRequest.newBuilder(URI.create("http://localhost:" + port + path))
                .header("Content-Type", "application/json").header("X-Correlation-Id", correlationId)
                .POST(HttpRequest.BodyPublishers.ofString(json)).build();
        return http.send(request, HttpResponse.BodyHandlers.ofString());
    }

    private static String field(String json, String name) {
        int start = json.indexOf("\"" + name + "\":\"") + name.length() + 4;
        return json.substring(start, json.indexOf('"', start));
    }
}
