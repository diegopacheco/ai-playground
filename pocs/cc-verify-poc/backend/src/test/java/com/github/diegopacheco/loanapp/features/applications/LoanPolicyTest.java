package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.math.BigDecimal;
import org.junit.jupiter.api.Test;

class LoanPolicyTest {

    @Test
    void monthlyPaymentMatchesTheStandardAmortizationTableAtNinePercent() {
        assertEquals(new BigDecimal("318.00"), LoanPolicy.monthlyPayment(new BigDecimal("10000"), 36));
        assertEquals(new BigDecimal("171.07"), LoanPolicy.monthlyPayment(new BigDecimal("1000"), 6));
        assertEquals(new BigDecimal("2075.84"), LoanPolicy.monthlyPayment(new BigDecimal("100000"), 60));
    }

    @Test
    void aLongerTermLowersThePaymentButTheBorrowerPaysMoreInTotal() {
        BigDecimal shortPay = LoanPolicy.monthlyPayment(new BigDecimal("20000"), 12);
        BigDecimal longPay = LoanPolicy.monthlyPayment(new BigDecimal("20000"), 48);
        assertTrue(longPay.compareTo(shortPay) < 0);
        assertTrue(longPay.multiply(BigDecimal.valueOf(48)).compareTo(shortPay.multiply(BigDecimal.valueOf(12))) > 0);
    }

    @Test
    void paymentAtExactlyThirtyPercentOfIncomeIsStillApprovedAutomatically() {
        Decision d = LoanPolicy.decide(terms("12720"));
        assertInstanceOf(Decision.Approved.class, d);
        assertTrue(d.reason().contains("30.0%"), d.reason());
    }

    @Test
    void paymentJustOverThirtyPercentGoesToAHumanReviewer() {
        assertInstanceOf(Decision.NeedsReview.class, LoanPolicy.decide(terms("12719")));
    }

    @Test
    void paymentAtExactlyFortyFivePercentIsTheLastCaseAReviewerCanStillSee() {
        assertInstanceOf(Decision.NeedsReview.class, LoanPolicy.decide(terms("8480")));
    }

    @Test
    void paymentOverFortyFivePercentIsDeclinedBecauseTheBorrowerCannotAffordIt() {
        Decision d = LoanPolicy.decide(terms("8479"));
        assertInstanceOf(Decision.Declined.class, d);
        assertTrue(d.reason().contains("over 45%"), d.reason());
    }

    private static LoanTerms terms(String annualIncome) {
        return new LoanTerms(new BigDecimal("10000"), 36, new BigDecimal(annualIncome));
    }
}
