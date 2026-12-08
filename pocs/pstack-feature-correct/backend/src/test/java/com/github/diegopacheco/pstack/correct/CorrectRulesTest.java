package com.github.diegopacheco.pstack.correct;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

class CorrectRulesTest {
    private static final Path MAIN = Path.of("src/main/java");
    private static final Path PAST_MISTAKES = Path.of("src/test/resources/correct/past-mistakes");

    static Stream<String> ruleIds() {
        return SourceRules.ALL.stream().map(SourceRule::id);
    }

    @Test
    void mainSourcesFollowEveryRule() throws IOException {
        List<Violation> violations;
        try (Stream<Path> files = Files.walk(MAIN)) {
            violations = files.filter(p -> p.toString().endsWith(".java"))
                    .flatMap(p -> SourceRules.scan(p.getFileName().toString(), read(p)).stream())
                    .toList();
        }
        assertEquals(List.of(), violations, "fix each violation the way its message says");
    }

    @ParameterizedTest
    @MethodSource("ruleIds")
    void everyRuleFailsOnTheRealPastMistakeItWasWrittenFor(String ruleId) throws IOException {
        try (Stream<Path> fixtures = Files.list(PAST_MISTAKES.resolve(ruleId))) {
            List<Path> files = fixtures.toList();
            assertFalse(files.isEmpty(), ruleId + " has no past mistake to prove it");
            for (Path fixture : files) {
                String fileName = fixture.getFileName().toString().replace(".txt", "");
                assertTrue(SourceRules.scan(fileName, read(fixture)).stream().anyMatch(v -> v.ruleId().equals(ruleId)),
                        ruleId + " did not catch " + fixture);
            }
        }
    }

    private static String read(Path path) {
        try {
            return Files.readString(path);
        } catch (IOException e) {
            throw new IllegalStateException("cannot read " + path, e);
        }
    }
}
