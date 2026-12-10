package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import com.github.diegopacheco.loanapp.support.Property;
import java.math.BigDecimal;
import org.junit.jupiter.api.Test;

class MoneyPropertyTest {

    @Test
    void moneyIsStoredAsExactCentsOrRefusedNeverRoundedSilently() {
        Property.forAll(50_000, r -> BigDecimal.valueOf(r.nextLong(-1_000_000_000L, 1_000_000_000L), r.nextInt(-3, 7)), value -> {
            if (value.stripTrailingZeros().scale() > 2) {
                assertThrows(InvalidValue.class, () -> Money.cents(value, "amount"));
            } else {
                BigDecimal cents = Money.cents(value, "amount");
                assertEquals(2, cents.scale());
                assertEquals(0, cents.compareTo(value), "value must not change");
            }
        });
    }
}
