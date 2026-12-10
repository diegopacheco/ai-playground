package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;
import org.junit.jupiter.api.Test;

class BoundaryValuesTest {
    private static final BigDecimal INCOME = new BigDecimal("50000");

    @Test
    void amountsOutsideTheProductRangeAreRefusedBeforeAnyDecision() {
        assertThrows(InvalidValue.class, () -> new LoanTerms(new BigDecimal("999.99"), 12, INCOME));
        assertThrows(InvalidValue.class, () -> new LoanTerms(new BigDecimal("100000.01"), 12, INCOME));
        new LoanTerms(new BigDecimal("1000"), 12, INCOME);
        new LoanTerms(new BigDecimal("100000"), 12, INCOME);
    }

    @Test
    void termsOutsideSixToSixtyMonthsAreRefused() {
        assertThrows(InvalidValue.class, () -> new LoanTerms(new BigDecimal("5000"), 5, INCOME));
        assertThrows(InvalidValue.class, () -> new LoanTerms(new BigDecimal("5000"), 61, INCOME));
        new LoanTerms(new BigDecimal("5000"), 6, INCOME);
        new LoanTerms(new BigDecimal("5000"), 60, INCOME);
    }

    @Test
    void zeroIncomeIsRefusedSoTheIncomeShareNeverDividesByZero() {
        assertThrows(InvalidValue.class, () -> new LoanTerms(new BigDecimal("5000"), 12, BigDecimal.ZERO));
    }

    @Test
    void applicantNeedsANameAndAnEmailThatCanReceiveTheDecision() {
        assertThrows(InvalidValue.class, () -> new Applicant(" ", "ana@bank.test"));
        assertThrows(InvalidValue.class, () -> new Applicant("Ana", "ana"));
        assertThrows(InvalidValue.class, () -> new Applicant("Ana", "ana@bank"));
        assertEquals("ana@bank.test", new Applicant(" Ana ", " Ana@Bank.test ").email());
    }
}
