package com.github.diegopacheco.loanapp.support;

import java.math.BigDecimal;
import java.util.List;
import java.util.Random;

public final class Gen {
    private static final String LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ";

    private Gen() {
    }

    @SafeVarargs
    public static <T> T oneOf(Random r, T... values) {
        return values[r.nextInt(values.length)];
    }

    public static <T> T oneOf(Random r, List<T> values) {
        return values.get(r.nextInt(values.size()));
    }

    public static String letters(Random r, int length) {
        StringBuilder b = new StringBuilder(length);
        for (int i = 0; i < length; i++) {
            b.append(LETTERS.charAt(r.nextInt(LETTERS.length())));
        }
        return b.toString();
    }

    public static String text(Random r) {
        return switch (r.nextInt(8)) {
            case 0 -> null;
            case 1 -> "";
            case 2 -> "   ";
            case 3 -> "Žoë 李 😀 Ünïcode";
            case 4 -> letters(r, 120);
            case 5 -> letters(r, 121);
            case 6 -> letters(r, r.nextInt(2000));
            default -> letters(r, 1 + r.nextInt(30));
        };
    }

    public static String email(Random r) {
        return switch (r.nextInt(6)) {
            case 0 -> null;
            case 1 -> letters(r, 5).trim();
            case 2 -> "x".repeat(190) + "@mail.com";
            case 3 -> "x".repeat(192) + "@mail.com";
            case 4 -> "x".repeat(r.nextInt(400)) + "@m.co";
            default -> "u" + r.nextInt(100000) + "@mail.com";
        };
    }

    public static BigDecimal money(Random r) {
        return switch (r.nextInt(14)) {
            case 0 -> null;
            case 1 -> BigDecimal.ZERO;
            case 2 -> new BigDecimal("-1");
            case 3 -> new BigDecimal("0.01");
            case 4 -> new BigDecimal("1199.99");
            case 5 -> new BigDecimal("1200");
            case 6 -> new BigDecimal("10000000");
            case 7 -> new BigDecimal("10000000.01");
            case 8 -> new BigDecimal("1e15");
            case 9 -> new BigDecimal("100000");
            case 10 -> new BigDecimal("100000.01");
            case 11 -> BigDecimal.valueOf(r.nextLong(1, 2_000_000_000L), r.nextInt(4));
            case 12 -> new BigDecimal("0.001");
            default -> BigDecimal.valueOf(r.nextLong(0, 30_000_000L), 2);
        };
    }

    public static Integer integer(Random r, int low, int high) {
        return switch (r.nextInt(6)) {
            case 0 -> null;
            case 1 -> low;
            case 2 -> high;
            case 3 -> low - 1;
            case 4 -> high + 1;
            default -> r.nextInt(low - 50, high + 50);
        };
    }
}
