package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import com.github.diegopacheco.loanapp.features.states.StateTaxes;
import com.github.diegopacheco.loanapp.features.versions.ActiveVersions;
import com.github.diegopacheco.loanapp.features.versions.VersionCatalog;
import com.github.diegopacheco.loanapp.platform.InvalidValue;
import com.github.diegopacheco.loanapp.platform.Rejected;
import com.github.diegopacheco.loanapp.support.Gen;
import com.github.diegopacheco.loanapp.support.Property;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.RecordComponent;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;

class AcceptedInputFitsTheDatabasePropertyTest {
    private static final Instant NOW = Instant.parse("2026-12-09T10:00:00Z");
    private static final Map<String, Map<String, int[]>> COLUMNS = columns();
    private static final List<String> STATE_CODES = StateTaxes.all().stream().map(s -> s.code()).toList();

    record Input(SubmitApplicationRequest request, ActiveVersions active) {
    }

    @Test
    void everyRequestIsEitherRefusedWithAReadableErrorOrFitsEveryDatabaseColumn() {
        int[] accepted = {0};
        Property.forAll(20_000, AcceptedInputFitsTheDatabasePropertyTest::input, in -> {
            LoanApplication app;
            try {
                LoanCase c = in.request().loanCase(in.active());
                app = LoanApplication.of(in.request().applicant(), c, LoanPolicy.decide(c), NOW);
            } catch (InvalidValue | Rejected expected) {
                return;
            }
            accepted[0]++;
            assertFits("loan_applications", app);
            app.factors().forEach(f -> assertFits("application_factors", f));
        });
        assertTrue(accepted[0] > 1000, "the generator must produce enough valid cases, got " + accepted[0]);
    }

    @Test
    void everyReviewReasonIsEitherRefusedOrFitsItsColumn() {
        Property.forAll(5_000, Gen::text, text -> {
            try {
                ReviewNote note = new ReviewNote(text);
                assertTrue(note.text().length() <= COLUMNS.get("loan_applications").get("review_note")[0]);
            } catch (InvalidValue expected) {
                assertTrue(text == null || text.strip().length() < ReviewNote.MIN || text.strip().length() > ReviewNote.MAX);
            }
        });
    }

    @Test
    void theSchemaHasAColumnForEveryStoredField() {
        for (RecordComponent rc : LoanApplication.class.getRecordComponents()) {
            if (!rc.getName().equals("factors")) {
                assertTrue(COLUMNS.get("loan_applications").containsKey(snake(rc.getName())), rc.getName());
            }
        }
        assertEquals(4, COLUMNS.get("application_factors").size());
    }

    static Input input(Random r) {
        ActiveVersions active = new ActiveVersions(Gen.oneOf(r, VersionCatalog.policies()), Gen.oneOf(r, VersionCatalog.terms()));
        Object[] f = {
                "Ana " + Gen.letters(r, 8),
                "a" + r.nextInt(999) + "@mail.com",
                Gen.oneOf(r, STATE_CODES),
                BigDecimal.valueOf(r.nextLong(1200, 10_000_000)),
                BigDecimal.valueOf(r.nextLong(1000, 100_001)),
                r.nextInt(6, 61),
                r.nextInt(300, 851),
                BigDecimal.valueOf(r.nextLong(0, 10_000_001), 2),
                r.nextInt(0, 61),
                r.nextBoolean() ? null : new CoBorrowerRequest("Bo " + Gen.letters(r, 5), BigDecimal.valueOf(r.nextLong(1, 10_000_000))),
                active.policy().version(),
                active.terms().version()};
        int broken = r.nextInt(3) == 0 ? -1 : r.nextInt(f.length);
        for (int i = 0; i < f.length; i++) {
            if (i == broken || r.nextInt(20) == 0) {
                f[i] = extreme(r, i);
            }
        }
        SubmitApplicationRequest req = new SubmitApplicationRequest((String) f[0], (String) f[1], (String) f[2],
                (BigDecimal) f[3], (BigDecimal) f[4], (Integer) f[5], (Integer) f[6], (BigDecimal) f[7], (Integer) f[8],
                (CoBorrowerRequest) f[9], (String) f[10], (String) f[11]);
        return new Input(req, active);
    }

    private static Object extreme(Random r, int field) {
        return switch (field) {
            case 0 -> Gen.text(r);
            case 1 -> Gen.email(r);
            case 2 -> Gen.oneOf(r, " ca ", "ZZ", null, "", "tx");
            case 3, 4, 7 -> Gen.money(r);
            case 5 -> Gen.integer(r, 6, 72);
            case 6 -> Gen.integer(r, 300, 850);
            case 8 -> Gen.integer(r, 0, 60);
            case 9 -> new CoBorrowerRequest(Gen.text(r), Gen.money(r));
            case 10 -> Gen.oneOf(r, "P1", "P2", "P9", null, "");
            default -> Gen.oneOf(r, "T1", "T2", "T9", null, "t1");
        };
    }

    private static void assertFits(String table, Record row) {
        Map<String, int[]> cols = COLUMNS.get(table);
        for (RecordComponent rc : row.getClass().getRecordComponents()) {
            int[] spec = cols.get(snake(rc.getName()));
            Object value;
            try {
                value = rc.getAccessor().invoke(row);
            } catch (ReflectiveOperationException e) {
                throw new IllegalStateException(e);
            }
            if (spec == null || value == null) {
                continue;
            }
            switch (value) {
                case String s -> assertTrue(s.length() <= spec[0], table + "." + rc.getName() + " length " + s.length() + " > " + spec[0]);
                case Enum<?> e -> assertTrue(e.name().length() <= spec[0], rc.getName());
                case BigDecimal d -> {
                    assertTrue(d.scale() <= spec[1], table + "." + rc.getName() + " scale " + d.scale());
                    assertTrue(d.precision() - d.scale() <= spec[0] - spec[1], table + "." + rc.getName() + " = " + d + " overflows numeric(" + spec[0] + "," + spec[1] + ")");
                }
                default -> {
                }
            }
        }
    }

    private static String snake(String camel) {
        return camel.replaceAll("([A-Z])", "_$1").toLowerCase();
    }

    private static Map<String, Map<String, int[]>> columns() {
        String sql;
        try (InputStream in = AcceptedInputFitsTheDatabasePropertyTest.class.getResourceAsStream("/schema.sql")) {
            sql = new String(in.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        Map<String, Map<String, int[]>> tables = new HashMap<>();
        Matcher t = Pattern.compile("create table if not exists (\\w+) \\((.*?)\\n\\);", Pattern.DOTALL).matcher(sql);
        Pattern col = Pattern.compile("^\\s+(\\w+) (?:varchar|char)\\((\\d+)\\)|^\\s+(\\w+) numeric\\((\\d+), (\\d+)\\)|^\\s+(\\w+) (?:int|bigint|bigserial|timestamp)", Pattern.MULTILINE);
        while (t.find()) {
            Map<String, int[]> cols = new HashMap<>();
            Matcher c = col.matcher(t.group(2));
            while (c.find()) {
                if (c.group(1) != null) {
                    cols.put(c.group(1), new int[] {Integer.parseInt(c.group(2)), 0});
                } else if (c.group(3) != null) {
                    cols.put(c.group(3), new int[] {Integer.parseInt(c.group(4)), Integer.parseInt(c.group(5))});
                } else {
                    cols.put(c.group(6), new int[] {Integer.MAX_VALUE, 0});
                }
            }
            tables.put(t.group(1), cols);
        }
        if (!tables.containsKey("loan_applications") || !tables.containsKey("application_factors")) {
            fail("schema.sql could not be parsed");
        }
        tables.get("application_factors").remove("application_id");
        tables.get("application_factors").remove("position");
        return tables;
    }
}
