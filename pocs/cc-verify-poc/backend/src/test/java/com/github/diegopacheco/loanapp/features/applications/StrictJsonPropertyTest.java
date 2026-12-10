package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.github.diegopacheco.loanapp.platform.JsonConfig;
import com.github.diegopacheco.loanapp.support.Gen;
import com.github.diegopacheco.loanapp.support.Property;
import java.math.BigDecimal;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;
import tools.jackson.core.JacksonException;
import tools.jackson.databind.json.JsonMapper;

class StrictJsonPropertyTest {
    private static final JsonMapper JSON = JsonConfig.strict(JsonMapper.builder()).build();
    private static final List<String> WHOLE = List.of("termMonths", "creditScore", "yearsEmployed");
    private static final List<String> DECIMAL = List.of("annualIncome", "amount", "monthlyDebts");
    private static final List<String> TEXT = List.of("applicantName", "email", "state", "policyVersion", "termsVersion");
    private static final Map<String, String> VALID = Map.ofEntries(
            Map.entry("applicantName", "\"Ana\""), Map.entry("email", "\"ana@mail.com\""), Map.entry("state", "\"TX\""),
            Map.entry("annualIncome", "60000"), Map.entry("amount", "10000.50"), Map.entry("termMonths", "36"),
            Map.entry("creditScore", "700"), Map.entry("monthlyDebts", "0"), Map.entry("yearsEmployed", "3"),
            Map.entry("policyVersion", "\"P1\""), Map.entry("termsVersion", "\"T1\""));

    record Bad(String field, String json) {
    }

    @Test
    void aValueOfTheWrongJsonTypeIsAlwaysRefusedNeverConverted() {
        Property.forAll(5_000, StrictJsonPropertyTest::bad, bad ->
                assertThrows(JacksonException.class, () -> JSON.readValue(bad.json(), SubmitApplicationRequest.class), bad.json()));
    }

    @Test
    void aReviewReasonMustBeJsonText() {
        Property.forAll(2_000, r -> Gen.oneOf(r, String.valueOf(r.nextLong()), String.valueOf(r.nextDouble()), "true", "false"), raw ->
                assertThrows(JacksonException.class, () -> JSON.readValue("{\"reason\":" + raw + "}", ReviewRequest.class)));
        assertEquals("checked the pay stubs", JSON.readValue("{\"reason\":\"checked the pay stubs\"}", ReviewRequest.class).reason());
    }

    @Test
    void wellTypedJsonStillReadsExactly() {
        SubmitApplicationRequest req = JSON.readValue(json(VALID), SubmitApplicationRequest.class);
        assertEquals(700, req.creditScore());
        assertEquals(new BigDecimal("10000.50"), req.amount());
        assertEquals("P1", req.policyVersion());
    }

    private static Bad bad(Random r) {
        String field;
        String value;
        switch (r.nextInt(3)) {
            case 0 -> {
                field = Gen.oneOf(r, WHOLE);
                value = Gen.oneOf(r, r.nextInt(1000) + "." + (1 + r.nextInt(9)), r.nextInt(900) + ".0", "\"" + r.nextInt(900) + "\"", "true", r.nextInt(900) + "e-1");
            }
            case 1 -> {
                field = Gen.oneOf(r, DECIMAL);
                value = Gen.oneOf(r, "\"" + r.nextInt(100000) + "\"", "true", "false", "\"lots\"");
            }
            default -> {
                field = Gen.oneOf(r, TEXT);
                value = Gen.oneOf(r, String.valueOf(r.nextInt()), String.valueOf(r.nextDouble()), "true", "false");
            }
        }
        Map<String, String> fields = new HashMap<>(VALID);
        fields.put(field, value);
        return new Bad(field, json(fields));
    }

    private static String json(Map<String, String> fields) {
        StringBuilder b = new StringBuilder("{");
        fields.forEach((k, v) -> b.append(b.length() > 1 ? "," : "").append('"').append(k).append("\":").append(v));
        return b.append('}').toString();
    }
}
