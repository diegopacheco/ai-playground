package com.github.diegopacheco.springaiagent.web;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

import com.github.diegopacheco.springaiagent.claude.ClaudeCliException;
import com.github.diegopacheco.springaiagent.claude.CliRunner;
import org.junit.jupiter.api.Test;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.context.TestConfiguration;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Primary;
import org.springframework.core.env.Environment;

import static org.assertj.core.api.Assertions.assertThat;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class AgentApiIT {

    @TestConfiguration
    static class FakeClaude {

        @Bean
        @Primary
        CliRunner fakeCliRunner() {
            return (command, input) -> {
                String system = command.getLast();
                if (input.contains("boom")) {
                    throw new ClaudeCliException("claude exited with 1: not logged in");
                }
                if (system.contains("cancelled flight")) {
                    String city = input.contains("Paris") ? "Paris" : "Montreal";
                    return "{\"flight\":\"AF1234\",\"destination\":\"" + city + "\",\"arriveBy\":\"23:59:00\"}";
                }
                if (system.equals("You are a poet.")) {
                    return "Spring wakes the coffee";
                }
                return "Bonjour";
            };
        }
    }

    @Autowired
    private Environment environment;

    private final HttpClient http = HttpClient.newHttpClient();

    @Test
    void chatAnswersThroughTheCliModelAndEchoesTheCorrelationId() throws Exception {
        HttpResponse<String> response = post("/api/chat", "{\"message\":\"Say hi in French\"}", "abc-123");

        assertThat(response.statusCode()).isEqualTo(200);
        assertThat(response.body()).isEqualTo("{\"answer\":\"Bonjour\"}");
        assertThat(response.headers().firstValue("X-Correlation-Id")).hasValue("abc-123");
    }

    @Test
    void blankMessageIsRejectedBeforeAnyModelCall() throws Exception {
        HttpResponse<String> response = post("/api/chat", "{\"message\":\" \"}", "x");

        assertThat(response.statusCode()).isEqualTo(400);
        assertThat(response.body()).contains("message must not be blank");
    }

    @Test
    void rebookReturnsTheBestOptionAndTheAlternatives() throws Exception {
        HttpResponse<String> response = post("/api/rebook", "{\"message\":\"AF1234 to Montreal cancelled\"}", "x");

        assertThat(response.statusCode()).isEqualTo(200);
        assertThat(response.body()).contains("\"best\":{\"mode\":\"PARTNERS\",\"carrier\":\"Air Canada\"")
                .contains("Via Rail");
    }

    @Test
    void rebookToACityWithNoOptionIsNotFound() throws Exception {
        HttpResponse<String> response = post("/api/rebook", "{\"message\":\"AF1234 to Paris cancelled\"}", "x");

        assertThat(response.statusCode()).isEqualTo(404);
        assertThat(response.body()).contains("No option reaches Paris by 23:59");
    }

    @Test
    void cliFailureIsABadGatewayWithTheCliMessage() throws Exception {
        HttpResponse<String> response = post("/api/chat", "{\"message\":\"boom\"}", "x");

        assertThat(response.statusCode()).isEqualTo(502);
        assertThat(response.body()).contains("not logged in");
    }

    @Test
    void haikuWaitsForApprovalThenResumesTheSameRun() throws Exception {
        HttpResponse<String> draft = post("/api/haiku", "{\"topic\":\"coffee\"}", "x");
        String sessionId = field(draft.body(), "sessionId");
        String runId = field(draft.body(), "runId");

        HttpResponse<String> review = post("/api/haiku/" + sessionId + "/" + runId + "/review",
                "{\"approved\":false,\"comment\":\"more coffee\"}", "x");

        assertThat(draft.body()).contains("\"haiku\":\"Spring wakes the coffee\"");
        assertThat(review.statusCode()).isEqualTo(200);
        assertThat(review.body()).isEqualTo("{\"approved\":false,\"comment\":\"more coffee\"}");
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
