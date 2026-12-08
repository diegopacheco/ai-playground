package com.github.diegopacheco.pstack.correct;

record Violation(String ruleId, String file, int line, String fix) {
    @Override
    public String toString() {
        return file + ":" + line + " [" + ruleId + "] " + fix;
    }
}
