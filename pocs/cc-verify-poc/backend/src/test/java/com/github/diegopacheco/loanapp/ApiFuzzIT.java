package com.github.diegopacheco.loanapp;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.github.diegopacheco.loanapp.support.Gen;
import com.github.diegopacheco.loanapp.support.Property;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class ApiFuzzIT {
    private static final Set<Integer> HANDLED = Set.of(200, 201, 400, 404, 409);
    private final HttpClient http = HttpClient.newHttpClient();

    @LocalServerPort
    int port;

    record Payload(String json, boolean wrongType) {
        @Override
        public String toString() {
            return json.length() > 400 ? json.substring(0, 400) + "..." : json;
        }
    }

    @Test
    void noRandomSubmissionEverCrashesTheServerAndEveryAcceptedOneReloadsIdentically() {
        int[] created = {0};
        int before = count();
        Property.forAll(400, ApiFuzzIT::payload, p -> {
            HttpResponse<String> res = send("POST", "/api/applications", p.json());
            assertTrue(HANDLED.contains(res.statusCode()), res.statusCode() + " " + res.body());
            if (p.wrongType()) {
                assertEquals(400, res.statusCode(), "a wrongly typed field must be refused: " + res.body());
                assertTrue(res.body().contains("has the wrong type"), res.body());
            }
            if (res.statusCode() == 201) {
                created[0]++;
                String id = res.body().replaceAll("^\\{\"id\":(\\d+).*", "$1");
                assertEquals(res.body(), send("GET", "/api/applications/" + id, null).body());
            } else {
                assertTrue(res.body().contains("\"detail\""), "every refusal explains itself: " + res.body());
            }
        });
        assertEquals(before + created[0], count(), "only accepted submissions may be stored");
        assertTrue(created[0] > 20, "the generator must produce enough valid cases, got " + created[0]);
    }

    @Test
    void noRandomPathOrReviewBodyEverCrashesTheServer() {
        Property.forAll(200, r -> Gen.oneOf(r, "abc", "-1", "0", "1.5", "99999999999999999999", "%20", String.valueOf(r.nextLong()), Gen.letters(r, 4).trim() + "x"), id -> {
            String path = java.net.URLEncoder.encode(id, java.nio.charset.StandardCharsets.UTF_8).replace("+", "%20");
            HttpResponse<String> get = send("GET", "/api/applications/" + path, null);
            assertTrue(HANDLED.contains(get.statusCode()), id + " " + get.statusCode() + " " + get.body());
            HttpResponse<String> review = send("POST", "/api/applications/" + path + "/approve", "{\"reason\":\"checked every document\"}");
            assertTrue(HANDLED.contains(review.statusCode()), id + " " + review.statusCode() + " " + review.body());
        });
    }

    private static Payload payload(Random r) {
        Map<String, String> f = new LinkedHashMap<>();
        boolean realistic = r.nextInt(3) == 0;
        f.put("applicantName", realistic ? q("Ana") : text(r));
        f.put("email", realistic ? q("a" + r.nextInt(999) + "@mail.com") : nullable(Gen.email(r)));
        f.put("state", realistic ? q("TX") : Gen.oneOf(r, q("CA"), q(" or "), q("ZZ"), "null", q("")));
        f.put("annualIncome", realistic ? String.valueOf(r.nextInt(30_000, 300_000)) : num(r));
        f.put("amount", realistic ? String.valueOf(r.nextInt(1000, 100_000)) : num(r));
        f.put("termMonths", realistic ? String.valueOf(r.nextInt(6, 61)) : String.valueOf(Gen.integer(r, 6, 72)));
        f.put("creditScore", realistic ? String.valueOf(r.nextInt(300, 851)) : String.valueOf(Gen.integer(r, 300, 850)));
        f.put("monthlyDebts", realistic ? "0" : num(r));
        f.put("yearsEmployed", realistic ? String.valueOf(r.nextInt(0, 61)) : String.valueOf(Gen.integer(r, 0, 60)));
        f.put("coBorrower", r.nextBoolean() ? "null" : "{\"name\":" + text(r) + ",\"annualIncome\":" + num(r) + "}");
        f.put("policyVersion", r.nextInt(10) < 8 ? q("P1") : Gen.oneOf(r, q("P2"), "null", q("P9")));
        f.put("termsVersion", r.nextInt(10) < 8 ? q("T1") : Gen.oneOf(r, q("T2"), "null"));
        boolean wrongType = r.nextInt(5) == 0;
        if (wrongType) {
            List<String[]> options = new ArrayList<>();
            options.add(new String[] {"creditScore", r.nextInt(300, 850) + ".5"});
            options.add(new String[] {"termMonths", q("36")});
            options.add(new String[] {"amount", q("10000")});
            options.add(new String[] {"applicantName", String.valueOf(r.nextInt())});
            options.add(new String[] {"yearsEmployed", "true"});
            options.add(new String[] {"state", "12"});
            String[] o = Gen.oneOf(r, options);
            f.put(o[0], o[1]);
        }
        StringBuilder b = new StringBuilder("{");
        f.forEach((k, v) -> b.append(b.length() > 1 ? "," : "").append('"').append(k).append("\":").append(v));
        return new Payload(b.append('}').toString(), wrongType);
    }

    private static String text(Random r) {
        return nullable(Gen.text(r));
    }

    private static String nullable(String s) {
        return s == null ? "null" : q(s);
    }

    private static String num(Random r) {
        java.math.BigDecimal m = Gen.money(r);
        return m == null ? "null" : m.toPlainString();
    }

    private static String q(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    private int count() {
        return send("GET", "/api/applications", null).body().split("\"applicantName\"").length - 1;
    }

    private HttpResponse<String> send(String method, String path, String json) {
        try {
            HttpRequest.Builder b = HttpRequest.newBuilder(URI.create("http://localhost:" + port + path)).header("Content-Type", "application/json");
            b.method(method, json == null ? HttpRequest.BodyPublishers.noBody() : HttpRequest.BodyPublishers.ofString(json));
            return http.send(b.build(), HttpResponse.BodyHandlers.ofString());
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }
}
