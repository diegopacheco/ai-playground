package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.github.diegopacheco.loanapp.features.versions.ActiveVersions;
import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;
import org.junit.jupiter.api.Test;

class BoundaryValuesTest {
    private static final BigDecimal TEN_K = new BigDecimal("10000");
    private static final ActiveVersions ACTIVE = new ActiveVersions(Cases.P1, Cases.T1);

    @Test
    void amountAndTermLimitsComeFromTheTermsVersionAndAreInclusive() {
        new LoanTerms(new BigDecimal("1000"), 6, Cases.T1);
        new LoanTerms(new BigDecimal("100000"), 60, Cases.T1);
        new LoanTerms(new BigDecimal("150000"), 72, Cases.T2);
        InvalidValue low = assertThrows(InvalidValue.class, () -> new LoanTerms(new BigDecimal("999.99"), 12, Cases.T1));
        assertTrue(low.getMessage().contains("under terms T1"), low.getMessage());
        assertThrows(InvalidValue.class, () -> new LoanTerms(new BigDecimal("100000.01"), 12, Cases.T1));
        assertThrows(InvalidValue.class, () -> new LoanTerms(new BigDecimal("150000.01"), 12, Cases.T2));
        assertThrows(InvalidValue.class, () -> new LoanTerms(TEN_K, 5, Cases.T1));
        assertThrows(InvalidValue.class, () -> new LoanTerms(TEN_K, 61, Cases.T1));
        assertThrows(InvalidValue.class, () -> new LoanTerms(TEN_K, 73, Cases.T2));
        assertThrows(InvalidValue.class, () -> new LoanTerms(null, 12, Cases.T1));
    }

    @Test
    void moneyIsKeptInCentsSoTheSameApplicationReadsTheSameBeforeAndAfterSaving() {
        assertEquals(new BigDecimal("10000.00"), new LoanTerms(TEN_K, 12, Cases.T1).amount());
        assertEquals(new BigDecimal("5000.50"), Household.alone(new BigDecimal("5000.5")).applicantIncome());
        assertEquals(new BigDecimal("0.00"), new CreditProfile(700, BigDecimal.ZERO, 1).monthlyDebts());
        InvalidValue e = assertThrows(InvalidValue.class, () -> new LoanTerms(new BigDecimal("1000.005"), 12, Cases.T1));
        assertEquals("amount cannot have more than 2 decimals", e.getMessage());
        assertThrows(InvalidValue.class, () -> Household.alone(new BigDecimal("1.001")));
        assertThrows(InvalidValue.class, () -> new CoBorrower("Bo", new BigDecimal("1.001")));
        assertThrows(InvalidValue.class, () -> new CreditProfile(700, new BigDecimal("0.001"), 1));
    }

    @Test
    void creditProfileRefusesValuesNoBureauOrPayrollCouldProduce() {
        new CreditProfile(300, BigDecimal.ZERO, 0);
        new CreditProfile(850, new BigDecimal("99999"), 60);
        assertThrows(InvalidValue.class, () -> new CreditProfile(299, BigDecimal.ZERO, 0));
        assertThrows(InvalidValue.class, () -> new CreditProfile(851, BigDecimal.ZERO, 0));
        assertThrows(InvalidValue.class, () -> new CreditProfile(700, new BigDecimal("-0.01"), 0));
        assertThrows(InvalidValue.class, () -> new CreditProfile(700, null, 0));
        assertThrows(InvalidValue.class, () -> new CreditProfile(700, BigDecimal.ZERO, -1));
        assertThrows(InvalidValue.class, () -> new CreditProfile(700, BigDecimal.ZERO, 61));
    }

    @Test
    void householdIncomeMustBePositiveAndAddsTheCoBorrower() {
        assertThrows(InvalidValue.class, () -> Household.alone(BigDecimal.ZERO));
        assertThrows(InvalidValue.class, () -> Household.alone(null));
        assertThrows(InvalidValue.class, () -> new CoBorrower("  ", TEN_K));
        assertThrows(InvalidValue.class, () -> new CoBorrower("Bo", BigDecimal.ZERO));
        assertThrows(InvalidValue.class, () -> new CoBorrower("Bo", new BigDecimal("-1")));
        assertEquals(new BigDecimal("15000.00"), new Household(new BigDecimal("5000"), new CoBorrower(" Bo ", TEN_K)).grossAnnualIncome());
        assertEquals("Bo", new CoBorrower(" Bo ", TEN_K).name());
    }

    @Test
    void applicantNeedsANameAndAnEmailThatCanReceiveTheDecision() {
        assertThrows(InvalidValue.class, () -> new Applicant(" ", "ana@bank.test"));
        assertThrows(InvalidValue.class, () -> new Applicant(null, "ana@bank.test"));
        assertThrows(InvalidValue.class, () -> new Applicant("Ana", "ana"));
        assertThrows(InvalidValue.class, () -> new Applicant("Ana", "ana@bank"));
        assertThrows(InvalidValue.class, () -> new Applicant("Ana", "a b@bank.test"));
        assertThrows(InvalidValue.class, () -> new Applicant("Ana", null));
        assertEquals("ana@bank.test", new Applicant(" Ana ", " Ana@Bank.test ").email());
    }

    @Test
    void reviewReasonMustSayWhyInTenTo300Characters() {
        assertThrows(InvalidValue.class, () -> new ReviewNote(null));
        assertThrows(InvalidValue.class, () -> new ReviewNote("          "));
        assertThrows(InvalidValue.class, () -> new ReviewNote("too short"));
        assertEquals("ten chars!", new ReviewNote("   ten chars!   ").text());
        new ReviewNote("x".repeat(300));
        assertThrows(InvalidValue.class, () -> new ReviewNote("x".repeat(301)));
    }

    @Test
    void missingNumbersInTheRequestFailWithTheFieldNameNotANullPointer() {
        assertEquals("term is required", assertThrows(InvalidValue.class, () -> request(null, 700, 2, "TX", null).loanCase(ACTIVE)).getMessage());
        assertEquals("credit score is required", assertThrows(InvalidValue.class, () -> request(36, null, 2, "TX", null).loanCase(ACTIVE)).getMessage());
        assertEquals("years at current job is required", assertThrows(InvalidValue.class, () -> request(36, 700, null, "TX", null).loanCase(ACTIVE)).getMessage());
        assertThrows(InvalidValue.class, () -> request(36, 700, 2, "XX", null).loanCase(ACTIVE));
        assertThrows(InvalidValue.class, () -> request(36, 700, 2, null, null).loanCase(ACTIVE));
        assertThrows(InvalidValue.class, () -> request(36, 700, 2, "TX", new CoBorrowerRequest("", TEN_K)).loanCase(ACTIVE));
        assertNull(request(36, 700, 2, " tx ", null).loanCase(ACTIVE).household().coBorrower());
        assertEquals("TX", request(36, 700, 2, " tx ", null).loanCase(ACTIVE).state().code());
        assertThrows(com.github.diegopacheco.loanapp.platform.Rejected.class, () -> request(36, 700, 2, "TX", null).loanCase(new ActiveVersions(Cases.P2, Cases.T1)));
    }

    @Test
    void incomeDebtNameAndEmailHaveUpperLimitsSoTheyAlwaysFitTheDatabase() {
        assertThrows(InvalidValue.class, () -> Household.alone(new BigDecimal("1199.99")));
        Household.alone(new BigDecimal("1200"));
        Household.alone(new BigDecimal("10000000"));
        assertThrows(InvalidValue.class, () -> Household.alone(new BigDecimal("10000000.01")));
        assertThrows(InvalidValue.class, () -> Household.alone(new BigDecimal("1e15")));
        assertThrows(InvalidValue.class, () -> new CoBorrower("Bo", new BigDecimal("1e13")));
        assertThrows(InvalidValue.class, () -> new CreditProfile(700, new BigDecimal("100000.01"), 1));
        new Applicant("N".repeat(120), "a@b.co");
        assertThrows(InvalidValue.class, () -> new Applicant("N".repeat(121), "a@b.co"));
        assertThrows(InvalidValue.class, () -> new Applicant("Ana", "e".repeat(192) + "@mail.com"));
        assertThrows(InvalidValue.class, () -> new CoBorrower("N".repeat(121), TEN_K));
    }

    private static SubmitApplicationRequest request(Integer months, Integer credit, Integer years, String state, CoBorrowerRequest co) {
        return new SubmitApplicationRequest("Ana", "ana@bank.test", state, new BigDecimal("60000"), TEN_K, months, credit,
                BigDecimal.ZERO, years, co, "P1", "T1");
    }
}
