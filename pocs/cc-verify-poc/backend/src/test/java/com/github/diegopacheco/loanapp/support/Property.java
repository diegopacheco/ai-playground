package com.github.diegopacheco.loanapp.support;

import java.util.Random;
import java.util.function.Consumer;
import java.util.function.Function;

public final class Property {
    private Property() {
    }

    public static <T> void forAll(int tries, Function<Random, T> generator, Consumer<T> check) {
        long seed = Long.getLong("property.seed", System.nanoTime());
        Random random = new Random(seed);
        for (int i = 0; i < tries; i++) {
            T value = generator.apply(random);
            try {
                check.accept(value);
            } catch (AssertionError | RuntimeException e) {
                throw new AssertionError("property failed on try " + i + ", rerun with -Dproperty.seed=" + seed
                        + ", input: " + value, e);
            }
        }
    }
}
