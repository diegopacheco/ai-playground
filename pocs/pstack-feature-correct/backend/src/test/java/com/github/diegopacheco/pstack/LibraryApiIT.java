package com.github.diegopacheco.pstack;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.concurrent.ThreadLocalRandom;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class LibraryApiIT {
    private static final Pattern ID = Pattern.compile("\"id\":(\\d+)");
    private final HttpClient http = HttpClient.newHttpClient();

    @LocalServerPort
    int port;

    @Test
    void aMemberBorrowsUpToThreeBooksAndEachBookHasOneActiveLoan() throws Exception {
        long member = id(post("/api/members", "{\"name\":\"Ana\",\"email\":\"ana-" + suffix() + "@library.test\"}", 201));
        long first = newBook();
        long loan = id(post("/api/loans", loanJson(first, member), 201));
        assertTrue(post("/api/loans", loanJson(first, member), 409).contains("book is already on loan"));
        post("/api/loans/" + loan + "/return", "", 200);
        assertTrue(post("/api/loans/" + loan + "/return", "", 409).contains("already returned"));
        post("/api/loans", loanJson(first, member), 201);
        post("/api/loans", loanJson(newBook(), member), 201);
        post("/api/loans", loanJson(newBook(), member), 201);
        assertTrue(post("/api/loans", loanJson(newBook(), member), 409).contains("3 active loans"));
    }

    @Test
    void badInputIsRejectedAtTheBoundaryWithAProblemDetail() throws Exception {
        assertTrue(post("/api/books", "{\"isbn\":\"9780134685992\",\"title\":\"T\",\"author\":\"A\"}", 400).contains("check digit"));
        assertTrue(post("/api/members", "{\"name\":\"Bo\",\"email\":\"bo\"}", 400).contains("email"));
        assertTrue(post("/api/loans", loanJson(999_999_999L, 1), 404).contains("not found"));
    }

    @Test
    void theSameIsbnCannotBeAddedTwice() throws Exception {
        String isbn = isbn();
        post("/api/books", bookJson(isbn), 201);
        assertTrue(post("/api/books", bookJson(isbn), 409).contains("already exists"));
    }

    @Test
    void everyResponseCarriesTheCallersCorrelationId() throws Exception {
        HttpResponse<String> res = http.send(HttpRequest.newBuilder(uri("/api/books"))
                .header("X-Correlation-Id", "it-trace-1").GET().build(), HttpResponse.BodyHandlers.ofString());
        assertEquals("it-trace-1", res.headers().firstValue("X-Correlation-Id").orElseThrow());
    }

    private long newBook() throws Exception {
        return id(post("/api/books", bookJson(isbn()), 201));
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

    private static String loanJson(long book, long member) {
        return "{\"bookId\":" + book + ",\"memberId\":" + member + "}";
    }

    private static String bookJson(String isbn) {
        return "{\"isbn\":\"" + isbn + "\",\"title\":\"Book " + isbn + "\",\"author\":\"IT\"}";
    }

    private static String suffix() {
        return Long.toString(ThreadLocalRandom.current().nextLong(1_000_000_000L));
    }

    private static String isbn() {
        StringBuilder digits = new StringBuilder("979");
        for (int i = 0; i < 9; i++) {
            digits.append(ThreadLocalRandom.current().nextInt(10));
        }
        int sum = 0;
        for (int i = 0; i < 12; i++) {
            int d = digits.charAt(i) - '0';
            sum += i % 2 == 0 ? d : d * 3;
        }
        return digits.append((10 - sum % 10) % 10).toString();
    }
}
