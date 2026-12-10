package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.math.BigDecimal;
import java.math.MathContext;
import org.junit.jupiter.api.Test;

class PaymentMathTest {
    private static final BigDecimal NINE = new BigDecimal("9.00");
    private static final BigDecimal SEVEN_HALF = new BigDecimal("7.50");

    @Test
    void paymentsMatchAnIndependentAmortizationCalculation() {
        assertEquals(new BigDecimal("318.00"), LoanPolicy.monthlyPayment(new BigDecimal("10000"), 36, NINE));
        assertEquals(new BigDecimal("311.06"), LoanPolicy.monthlyPayment(new BigDecimal("10000"), 36, SEVEN_HALF));
        assertEquals(new BigDecimal("415.17"), LoanPolicy.monthlyPayment(new BigDecimal("20000"), 60, NINE));
        assertEquals(new BigDecimal("400.76"), LoanPolicy.monthlyPayment(new BigDecimal("20000"), 60, SEVEN_HALF));
        assertEquals(new BigDecimal("2593.52"), LoanPolicy.monthlyPayment(new BigDecimal("150000"), 72, SEVEN_HALF));
    }

    @Test
    void payingTheScheduleClearsTheDebtWithinRoundingForEveryAmountTermAndRate() {
        for (String amount : new String[] {"1000", "1234.56", "9999.99", "50000", "100000", "150000"}) {
            for (int months : new int[] {6, 7, 12, 37, 60, 72}) {
                for (BigDecimal rate : new BigDecimal[] {NINE, SEVEN_HALF}) {
                    BigDecimal principal = new BigDecimal(amount);
                    BigDecimal payment = LoanPolicy.monthlyPayment(principal, months, rate);
                    BigDecimal left = balanceAfterSchedule(principal, months, rate, payment);
                    assertTrue(left.abs().compareTo(BigDecimal.ONE) < 0,
                            amount + " over " + months + " at " + rate + " leaves " + left);
                    assertEquals(2, payment.scale());
                }
            }
        }
    }

    @Test
    void theLenderAlwaysEarnsInterestAndLongerTermsCostMoreInTotal() {
        BigDecimal principal = new BigDecimal("20000");
        BigDecimal previousTotal = principal;
        BigDecimal previousPayment = principal;
        for (int months = 6; months <= 72; months += 6) {
            BigDecimal payment = LoanPolicy.monthlyPayment(principal, months, NINE);
            BigDecimal total = payment.multiply(BigDecimal.valueOf(months));
            assertTrue(total.compareTo(previousTotal) > 0, "total at " + months + " months must grow");
            assertTrue(payment.compareTo(previousPayment) < 0, "payment at " + months + " months must shrink");
            previousTotal = total;
            previousPayment = payment;
        }
    }

    @Test
    void aLowerRateNeverRaisesThePayment() {
        for (int months = 6; months <= 72; months++) {
            BigDecimal amount = new BigDecimal("33333.33");
            assertTrue(LoanPolicy.monthlyPayment(amount, months, SEVEN_HALF)
                    .compareTo(LoanPolicy.monthlyPayment(amount, months, NINE)) < 0);
        }
    }

    private static BigDecimal balanceAfterSchedule(BigDecimal principal, int months, BigDecimal ratePercent, BigDecimal payment) {
        BigDecimal monthlyRate = ratePercent.divide(BigDecimal.valueOf(1200), MathContext.DECIMAL128);
        BigDecimal balance = principal;
        for (int i = 0; i < months; i++) {
            balance = balance.add(balance.multiply(monthlyRate, MathContext.DECIMAL128)).subtract(payment);
        }
        return balance;
    }
}
