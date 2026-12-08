package com.github.diegopacheco.pstack.features.books;

import com.github.diegopacheco.pstack.platform.InvalidValue;

public record Isbn(String value) {
    public Isbn {
        if (value == null) {
            throw new InvalidValue("isbn is required");
        }
        value = value.replace("-", "").strip();
        if (!value.matches("\\d{13}") || !checkDigitMatches(value)) {
            throw new InvalidValue("isbn must be 13 digits with a valid check digit");
        }
    }

    private static boolean checkDigitMatches(String digits) {
        int sum = 0;
        for (int i = 0; i < 12; i++) {
            int digit = digits.charAt(i) - '0';
            sum += i % 2 == 0 ? digit : digit * 3;
        }
        return (10 - sum % 10) % 10 == digits.charAt(12) - '0';
    }
}
