package com.github.diegopacheco.loanapp;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class LoanApplicationApiIT {
    private static final Pattern ID = Pattern.compile("\"id\":(\\d+)");
    private final HttpClient http = HttpClient.newHttpClient();

    @LocalServerPort
    int port;

    @Test
    void anAffordableLoanIsApprovedAndStoredWithItsPayment() throws Exception {
        String body = post("/api/applications", application("90000"), 201);
        assertTrue(body.contains("\"status\":\"APPROVED\""), body);
        assertTrue(body.contains("\"monthlyPayment\":318.00"), body);
        String fetched = get("/api/applications/" + id(body), 200);
        assertTrue(fetched.contains("\"status\":\"APPROVED\""), fetched);
    }

    @Test
    void aBorderlineLoanWaitsForAReviewerAndCanOnlyBeReviewedOnce() throws Exception {
        String body = post("/api/applications", application("10000"), 201);
        assertTrue(body.contains("\"status\":\"IN_REVIEW\""), body);
        long id = id(body);
        assertTrue(post("/api/applications/" + id + "/approve", "", 200).contains("\"status\":\"APPROVED\""));
        assertTrue(post("/api/applications/" + id + "/reject", "", 409).contains("cannot be reviewed again"));
    }

    @Test
    void anUnaffordableLoanIsDeclinedRightAway() throws Exception {
        String body = post("/api/applications", application("5000"), 201);
        assertTrue(body.contains("\"status\":\"REJECTED\""), body);
        assertTrue(body.contains("over 45%"), body);
    }

    @Test
    void badInputIsRejectedAtTheBoundaryWithAProblemDetail() throws Exception {
        assertTrue(post("/api/applications", "{\"applicantName\":\"Ana\",\"email\":\"ana@bank.test\",\"annualIncome\":50000,\"amount\":500,\"termMonths\":12}", 400).contains("amount"));
        assertTrue(post("/api/applications", "{\"applicantName\":\"Ana\",\"email\":\"ana\",\"annualIncome\":50000,\"amount\":5000,\"termMonths\":12}", 400).contains("email"));
        assertTrue(post("/api/applications", "{\"amount\":\"lots\"}", 400).contains("not valid JSON"));
        assertTrue(get("/api/applications/999999999", 404).contains("not found"));
    }

    @Test
    void everyResponseCarriesTheCallersCorrelationId() throws Exception {
        HttpResponse<String> res = http.send(HttpRequest.newBuilder(uri("/api/applications"))
                .header("X-Correlation-Id", "it-trace-1").GET().build(), HttpResponse.BodyHandlers.ofString());
        assertEquals("it-trace-1", res.headers().firstValue("X-Correlation-Id").orElseThrow());
    }

    private String application(String income) {
        return "{\"applicantName\":\"Ana\",\"email\":\"ana@bank.test\",\"annualIncome\":" + income
                + ",\"amount\":10000,\"termMonths\":36}";
    }

    private String get(String path, int expectedStatus) throws Exception {
        HttpResponse<String> res = http.send(HttpRequest.newBuilder(uri(path)).GET().build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(expectedStatus, res.statusCode(), res.body());
        return res.body();
    }

    private String post(String path, String json, int expectedStatus) throws Exception {
        HttpResponse<String> res = http.send(HttpRequest.newBuilder(uri(path))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(json)).build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(expectedStatus, res.statusCode(), res.body());
        return res.body();
    }

    private URI uri(String path) {
        return URI.create("http://localhost:" + port + path);
    }

    private static long id(String json) {
        Matcher m = ID.matcher(json);
        assertTrue(m.find(), json);
        return Long.parseLong(m.group(1));
    }
}
