package com.github.diegopacheco.pstack.correct;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;

final class SourceRules {
    static final List<SourceRule> ALL = List.of(
            SourceRule.of("no-comments", "^\\s*(//|/\\*|\\*)",
                    "delete the comment, name the code so it explains itself"),
            SourceRule.of("no-system-out", "System\\.(out|err)\\.",
                    "log through platform.AppLogger.of(YourClass.class)"),
            SourceRule.of("logger-factory", "LoggerFactory\\.getLogger",
                    "log through platform.AppLogger.of(YourClass.class)").allowedIn("AppLogger.java"),
            SourceRule.of("clock", "\\b(Instant|LocalDate|LocalDateTime|ZonedDateTime|OffsetDateTime)\\.now\\(\\s*\\)",
                    "inject java.time.Clock (platform.TimeConfig) and call clock.instant()"),
            SourceRule.of("field-injection", "@Autowired",
                    "use constructor injection with final fields"),
            SourceRule.of("controller-no-repository", "\\b\\w*Repository\\b|JdbcTemplate",
                    "call the feature service: BookCatalog, MemberDirectory or LoanService").onlyIn(".*Controller\\.java"));

    private SourceRules() {
    }

    static List<Violation> scan(String fileName, String source) {
        List<Violation> found = new ArrayList<>();
        for (SourceRule rule : ALL) {
            if (!rule.checks(fileName)) {
                continue;
            }
            Matcher matcher = rule.pattern().matcher(source);
            while (matcher.find()) {
                int line = (int) source.substring(0, matcher.start()).chars().filter(c -> c == '\n').count() + 1;
                found.add(new Violation(rule.id(), fileName, line, rule.fix()));
            }
        }
        return List.copyOf(found);
    }
}
