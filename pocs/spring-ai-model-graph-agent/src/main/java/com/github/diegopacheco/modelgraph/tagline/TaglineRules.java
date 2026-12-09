package com.github.diegopacheco.modelgraph.tagline;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public final class TaglineRules {

    public static final int MAX_WORDS = 10;
    public static final int MAX_ATTEMPTS = 3;
    static final List<String> BANNED = List.of("best", "revolutionary", "guaranteed", "world-class");

    private TaglineRules() {
    }

    public static Verdict check(Draft draft) {
        String text = draft.text().strip();
        if (text.isEmpty()) return new Verdict(draft, List.of("the tagline is empty"));
        List<String> problems = new ArrayList<>();
        int words = text.split("\\s+").length;
        if (words > MAX_WORDS) problems.add("it has " + words + " words, the limit is " + MAX_WORDS);
        String lower = text.toLowerCase(Locale.ROOT);
        BANNED.stream().filter(word -> lower.matches("(?s).*\\b" + word + "\\b.*"))
                .forEach(word -> problems.add("it uses the banned word '" + word + "'"));
        return new Verdict(draft, List.copyOf(problems));
    }
}
