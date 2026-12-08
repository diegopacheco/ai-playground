package com.github.diegopacheco.pstack.correct;

import java.util.regex.Pattern;

record SourceRule(String id, Pattern pattern, Pattern appliesTo, String allowedFile, String fix) {
    static SourceRule of(String id, String regex, String fix) {
        return new SourceRule(id, Pattern.compile(regex, Pattern.MULTILINE), Pattern.compile(".*\\.java"), "", fix);
    }

    SourceRule onlyIn(String fileRegex) {
        return new SourceRule(id, pattern, Pattern.compile(fileRegex), allowedFile, fix);
    }

    SourceRule allowedIn(String fileName) {
        return new SourceRule(id, pattern, appliesTo, fileName, fix);
    }

    boolean checks(String fileName) {
        return appliesTo.matcher(fileName).matches() && !fileName.equals(allowedFile);
    }
}
