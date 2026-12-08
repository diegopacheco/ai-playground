package com.github.diegopacheco.pstack.platform;

public final class Text {
    private Text() {
    }

    public static String required(String field, String value) {
        if (value == null || value.isBlank()) {
            throw new InvalidValue(field + " is required");
        }
        return value.strip();
    }
}
