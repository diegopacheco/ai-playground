package com.github.diegopacheco.loanapp.features.states;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;
import java.util.HashSet;
import java.util.Set;
import org.junit.jupiter.api.Test;

class StateTaxesTest {

    @Test
    void everyStateAndDcIsListedOnceWithASaneRate() {
        assertEquals(51, StateTaxes.all().size());
        Set<String> codes = new HashSet<>();
        StateTaxes.all().forEach(s -> {
            assertTrue(codes.add(s.code()), "duplicate " + s.code());
            assertTrue(s.code().matches("[A-Z]{2}"), s.code());
            assertTrue(s.ratePercent().signum() >= 0 && s.ratePercent().compareTo(BigDecimal.valueOf(15)) < 0, s.code());
        });
    }

    @Test
    void exactlyTheNineStatesWithoutWageTaxHaveAZeroRate() {
        Set<String> zero = new HashSet<>();
        StateTaxes.all().stream().filter(s -> s.ratePercent().signum() == 0).forEach(s -> zero.add(s.code()));
        assertEquals(Set.of("AK", "FL", "NV", "NH", "SD", "TN", "TX", "WA", "WY"), zero);
    }

    @Test
    void lookupIgnoresCaseAndSpacesButRefusesUnknownCodes() {
        assertEquals("CA", StateTaxes.find(" ca ").code());
        assertThrows(InvalidValue.class, () -> StateTaxes.find("XX"));
        assertThrows(InvalidValue.class, () -> StateTaxes.find(""));
        assertThrows(InvalidValue.class, () -> StateTaxes.find(null));
        assertThrows(InvalidValue.class, () -> StateTaxes.find("CAL"));
    }

    @Test
    void afterTaxRoundsToCentsAndNeverExceedsGross() {
        assertEquals(new BigDecimal("82125.00"), StateTaxes.find("OR").afterTax(new BigDecimal("90000")));
        assertEquals(new BigDecimal("0.01"), StateTaxes.find("TX").afterTax(new BigDecimal("0.01")));
        assertEquals(new BigDecimal("969.30"), StateTaxes.find("PA").afterTax(new BigDecimal("1000")));
        StateTaxes.all().forEach(s -> assertTrue(s.afterTax(new BigDecimal("123456.78")).compareTo(new BigDecimal("123456.78")) <= 0));
    }
}
