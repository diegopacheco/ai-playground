package com.github.diegopacheco.loanapp;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class LoanApplicationApiIT {
    private static final String REASON = "{\"reason\":\"pay stubs and bank statements checked\"}";
    private final HttpClient http = HttpClient.newHttpClient();

    @LocalServerPort
    int port;

    @Test
    void anApprovedApplicationStoresItsScoreFactorsAndVersionsAndReloadsTheSame() throws Exception {
        String body = send("POST", "/api/applications", application("90000", "TX", 700, 3, "0", null), 201);
        assertEquals("APPROVED", field(body, "status"));
        assertEquals("74", field(body, "score"));
        assertEquals("P1", field(body, "policyVersion"));
        assertEquals("T1", field(body, "termsVersion"));
        assertEquals("policy", field(body, "decidedBy"));
        String reloaded = send("GET", "/api/applications/" + field(body, "id"), null, 200);
        assertEquals(body, reloaded);
        assertInOrder(reloaded, "Credit score", "Debt to income", "Job stability", "Loan term", "Co-borrower");
        assertTrue(reloaded.contains("\"points\":29,\"maxPoints\":40"), reloaded);
    }

    @Test
    void stateTaxDecidesBetweenReviewAndDenialForTheSameApplicant() throws Exception {
        String texas = send("POST", "/api/applications", application("8480", "TX", 760, 6, "0", null), 201);
        String oregon = send("POST", "/api/applications", application("8480", "OR", 760, 6, "0", null), 201);
        assertEquals("IN_REVIEW", field(texas, "status"));
        assertEquals("REJECTED", field(oregon, "status"));
        assertEquals("8.75", field(oregon, "stateTaxPercent"));
        assertEquals("644.83", field(oregon, "netMonthlyIncome"));
    }

    @Test
    void aCoBorrowerIsStoredAndHerIncomeCountsTowardsTheDecision() throws Exception {
        String co = "{\"name\":\"Bo Lee\",\"annualIncome\":30000}";
        String body = send("POST", "/api/applications", application("8000", "TX", 760, 6, "0", co), 201);
        assertEquals("APPROVED", field(body, "status"));
        assertEquals("Bo Lee", field(body, "coBorrowerName"));
        assertEquals("30000.00", field(body, "coBorrowerIncome"));
        assertEquals("88", field(body, "score"));
        String alone = send("POST", "/api/applications", application("8000", "TX", 760, 6, "0", null), 201);
        assertEquals("REJECTED", field(alone, "status"));
        assertEquals("null", field(alone, "coBorrowerName"));
    }

    @Test
    void aReviewerMustGiveAReasonAndCanOnlyDecideOnce() throws Exception {
        String id = field(send("POST", "/api/applications", application("8480", "TX", 760, 6, "0", null), 201), "id");
        assertTrue(send("POST", "/api/applications/" + id + "/approve", null, 400).contains("review reason"));
        assertTrue(send("POST", "/api/applications/" + id + "/approve", "{\"reason\":\"ok\"}", 400).contains("review reason"));
        assertTrue(send("POST", "/api/applications/" + id + "/approve", "{}", 400).contains("review reason"));
        assertEquals("IN_REVIEW", field(send("GET", "/api/applications/" + id, null, 200), "status"));
        String approved = send("POST", "/api/applications/" + id + "/approve", REASON, 200);
        assertEquals("APPROVED", field(approved, "status"));
        assertEquals("reviewer", field(approved, "decidedBy"));
        assertEquals("pay stubs and bank statements checked", field(approved, "reviewNote"));
        assertTrue(field(approved, "reason").contains("a reviewer decides"));
        assertTrue(send("POST", "/api/applications/" + id + "/reject", REASON, 409).contains("cannot be reviewed again"));
        String auto = field(send("POST", "/api/applications", application("90000", "TX", 760, 6, "0", null), 201), "id");
        assertTrue(send("POST", "/api/applications/" + auto + "/reject", REASON, 409).contains("cannot be reviewed again"));
        send("POST", "/api/applications/999999999/approve", REASON, 404);
    }

    @Test
    void whenReviewersClickAtTheSameTimeExactlyOneDecisionWins() throws Exception {
        String id = field(send("POST", "/api/applications", application("8480", "TX", 760, 6, "0", null), 201), "id");
        int clicks = 8;
        CountDownLatch start = new CountDownLatch(1);
        List<Future<HttpResponse<String>>> results = new ArrayList<>();
        try (ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor()) {
            for (int i = 0; i < clicks; i++) {
                String action = i % 2 == 0 ? "approve" : "reject";
                results.add(pool.submit(() -> {
                    start.await();
                    return raw("POST", "/api/applications/" + id + "/" + action, REASON);
                }));
            }
            start.countDown();
            int ok = 0;
            int conflict = 0;
            String winner = "";
            for (Future<HttpResponse<String>> f : results) {
                HttpResponse<String> res = f.get();
                if (res.statusCode() == 200) {
                    ok++;
                    winner = field(res.body(), "status");
                } else if (res.statusCode() == 409) {
                    conflict++;
                }
            }
            assertEquals(1, ok, "exactly one review may succeed");
            assertEquals(clicks - 1, conflict);
            assertEquals(winner, field(send("GET", "/api/applications/" + id, null, 200), "status"));
        }
    }

    @Test
    void switchingVersionsChangesNewDecisionsButNeverRewritesOldOnes() throws Exception {
        String before = send("POST", "/api/applications", application("90000", "TX", 700, 3, "0", null), 201);
        assertEquals("APPROVED", field(before, "status"));
        try {
            String switched = send("PUT", "/api/versions/active", "{\"policyVersion\":\"P2\",\"termsVersion\":\"T2\"}", 200);
            assertEquals("P2", field(switched, "activePolicy"));
            assertEquals("T2", field(switched, "activeTerms"));
            String stale = application("90000", "TX", 700, 3, "0", null);
            int before409 = count();
            assertTrue(send("POST", "/api/applications", stale, 409).contains("reload and submit again"));
            assertEquals(before409, count(), "a stale form must not create an application");
            String after = send("POST", "/api/applications", p2t2(stale), 201);
            assertEquals("IN_REVIEW", field(after, "status"));
            assertEquals("P2", field(after, "policyVersion"));
            assertEquals("T2", field(after, "termsVersion"));
            assertEquals("311.06", field(after, "monthlyPayment"));
            send("POST", "/api/applications", p2t2(application("900000", "TX", 700, 3, "0", null).replace("\"amount\":10000", "\"amount\":150000")), 201);
            String old = send("GET", "/api/applications/" + field(before, "id"), null, 200);
            assertEquals("APPROVED", field(old, "status"));
            assertEquals("P1", field(old, "policyVersion"));
            assertEquals("318.00", field(old, "monthlyPayment"));
        } finally {
            send("PUT", "/api/versions/active", "{\"policyVersion\":\"P1\",\"termsVersion\":\"T1\"}", 200);
        }
        assertTrue(send("POST", "/api/applications", application("900000", "TX", 700, 3, "0", null).replace("\"amount\":10000", "\"amount\":150000"), 400).contains("under terms T1"));
    }

    @Test
    void anUnknownVersionIsRefusedAndTheActiveVersionsStayAsTheyWere() throws Exception {
        assertTrue(send("PUT", "/api/versions/active", "{\"policyVersion\":\"P9\",\"termsVersion\":\"T1\"}", 400).contains("unknown policy version"));
        assertTrue(send("PUT", "/api/versions/active", "{\"policyVersion\":\"P1\",\"termsVersion\":null}", 400).contains("unknown terms version"));
        String now = send("GET", "/api/versions", null, 200);
        assertEquals("P1", field(now, "activePolicy"));
        assertEquals("T1", field(now, "activeTerms"));
    }

    @Test
    void everyKindOfBadInputIsRefusedAtTheBoundaryWithAReadableMessage() throws Exception {
        String ok = application("60000", "TX", 700, 3, "0", null);
        String[][] cases = {
                {ok.replace("\"amount\":10000", "\"amount\":999"), "amount"},
                {ok.replace("\"termMonths\":36", "\"termMonths\":61"), "term"},
                {ok.replace(",\"termMonths\":36", ""), "term is required"},
                {ok.replace("\"state\":\"TX\"", "\"state\":\"ZZ\""), "state"},
                {ok.replace("\"creditScore\":700", "\"creditScore\":299"), "credit score"},
                {ok.replace("\"monthlyDebts\":0", "\"monthlyDebts\":-1"), "monthly debts"},
                {ok.replace("\"yearsEmployed\":3", "\"yearsEmployed\":61"), "years"},
                {ok.replace("\"annualIncome\":60000", "\"annualIncome\":0"), "income"},
                {ok.replace("\"email\":\"ana@bank.test\"", "\"email\":\"ana\""), "email"},
                {ok.replace("\"coBorrower\":null", "\"coBorrower\":{\"name\":\" \",\"annualIncome\":1000}"), "co-borrower name"},
                {ok.replace("\"coBorrower\":null", "\"coBorrower\":{\"name\":\"Bo\",\"annualIncome\":0}"), "co-borrower income"},
                {"{\"amount\":\"lots\"}", "field amount has the wrong type"},
                {ok.replace("\"creditScore\":700", "\"creditScore\":700.5"), "field creditScore has the wrong type"},
                {ok.replace("\"applicantName\":\"Ana\"", "\"applicantName\":12345"), "field applicantName has the wrong type"},
                {ok.replace("\"annualIncome\":60000", "\"annualIncome\":1e15"), "annual income"},
                {ok.replace("\"applicantName\":\"Ana\"", "\"applicantName\":\"" + "N".repeat(500) + "\""), "name"},
                {ok.replace(",\"policyVersion\":\"P1\"", ""), "policyVersion and termsVersion are required"},
                {"", "not valid JSON"},
        };
        for (String[] c : cases) {
            String body = send("POST", "/api/applications", c[0], 400);
            assertTrue(body.contains(c[1]), c[1] + " missing in " + body);
        }
        assertTrue(send("GET", "/api/applications/999999999", null, 404).contains("not found"));
        assertTrue(send("GET", "/api/applications/abc", null, 400).contains("id must be a whole number"));
        String inReview = field(send("POST", "/api/applications", application("8480", "TX", 760, 6, "0", null), 201), "id");
        assertTrue(send("POST", "/api/applications/" + inReview + "/approve", "{\"reason\":12345678901}", 400).contains("field reason has the wrong type"));
    }

    @Test
    void theStateListServesEveryStateWithItsRate() throws Exception {
        String body = send("GET", "/api/states", null, 200);
        assertEquals(51, body.split("\"code\"").length - 1);
        assertTrue(body.contains("{\"code\":\"OR\",\"name\":\"Oregon\",\"ratePercent\":8.75}"), body);
    }

    @Test
    void everyResponseCarriesTheCallersCorrelationId() throws Exception {
        HttpResponse<String> res = http.send(HttpRequest.newBuilder(uri("/api/applications"))
                .header("X-Correlation-Id", "it-trace-1").GET().build(), HttpResponse.BodyHandlers.ofString());
        assertEquals("it-trace-1", res.headers().firstValue("X-Correlation-Id").orElseThrow());
    }

    private static String application(String income, String state, int credit, int years, String debts, String coBorrower) {
        return "{\"applicantName\":\"Ana\",\"email\":\"ana@bank.test\",\"state\":\"" + state + "\",\"annualIncome\":" + income
                + ",\"amount\":10000,\"termMonths\":36,\"creditScore\":" + credit + ",\"monthlyDebts\":" + debts
                + ",\"yearsEmployed\":" + years + ",\"coBorrower\":" + coBorrower + ",\"policyVersion\":\"P1\",\"termsVersion\":\"T1\"}";
    }

    private static String p2t2(String json) {
        return json.replace("\"policyVersion\":\"P1\",\"termsVersion\":\"T1\"", "\"policyVersion\":\"P2\",\"termsVersion\":\"T2\"");
    }

    private int count() throws Exception {
        return send("GET", "/api/applications", null, 200).split("\"applicantName\"").length - 1;
    }

    private HttpResponse<String> raw(String method, String path, String json) throws Exception {
        HttpRequest.Builder b = HttpRequest.newBuilder(uri(path)).header("Content-Type", "application/json");
        b.method(method, json == null ? HttpRequest.BodyPublishers.noBody() : HttpRequest.BodyPublishers.ofString(json));
        return http.send(b.build(), HttpResponse.BodyHandlers.ofString());
    }

    private String send(String method, String path, String json, int expectedStatus) throws Exception {
        HttpResponse<String> res = raw(method, path, json);
        assertEquals(expectedStatus, res.statusCode(), method + " " + path + " " + res.body());
        return res.body();
    }

    private URI uri(String path) {
        return URI.create("http://localhost:" + port + path);
    }

    private static String field(String json, String name) {
        Matcher m = Pattern.compile("\"" + name + "\":(\"((?:[^\"\\\\]|\\\\.)*)\"|[^,}\\]]+)").matcher(json);
        assertTrue(m.find(), name + " not in " + json);
        return m.group(2) != null ? m.group(2) : m.group(1);
    }

    private static void assertInOrder(String text, String... parts) {
        int at = -1;
        for (String p : parts) {
            int next = text.indexOf(p, at + 1);
            assertTrue(next > at, p + " out of order in " + text);
            at = next;
        }
    }
}
