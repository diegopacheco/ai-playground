package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;
import org.junit.jupiter.api.Test;

class DecisionScenariosTest {

    @Test
    void theSameApplicantIsReviewedInTexasButDeniedInOregonBecauseStateTaxCutsTheIncome() {
        Decision texas = Cases.loan().income("8480").state("TX").decide();
        Decision oregon = Cases.loan().income("8480").state("OR").decide();
        assertEquals(new BigDecimal("45.0"), texas.assessment().paymentSharePercent());
        assertInstanceOf(Decision.NeedsReview.class, texas);
        assertEquals(53, texas.assessment().score());
        assertEquals(new BigDecimal("644.83"), oregon.assessment().netMonthlyIncome());
        assertEquals(new BigDecimal("49.3"), oregon.assessment().paymentSharePercent());
        assertInstanceOf(Decision.Declined.class, oregon);
        assertTrue(oregon.reason().contains("OR tax"), oregon.reason());
    }

    @Test
    void aCoBorrowerTurnsADenialIntoAnApproval() {
        Decision alone = Cases.loan().income("8000").decide();
        Decision together = Cases.loan().income("8000").coBorrower("Bo", "30000").decide();
        assertInstanceOf(Decision.Declined.class, alone);
        assertInstanceOf(Decision.Approved.class, together);
        assertEquals(88, together.assessment().score());
        assertEquals(new BigDecimal("10.0"), together.assessment().paymentSharePercent());
    }

    @Test
    void coBorrowerIncomeIsTaxedByTheSameStateAsTheApplicant() {
        Assessment a = LoanPolicy.assess(Cases.loan().income("8000").coBorrower("Bo", "30000").state("CA").build());
        assertEquals(new BigDecimal("2976.67"), a.netMonthlyIncome());
    }

    @Test
    void existingDebtsAloneMoveTheSameLoanFromApprovedToReviewToDenied() {
        Cases base = Cases.loan().credit(700).years(3);
        Decision noDebt = base.debts("0").decide();
        Decision someDebt = base.debts("2400").decide();
        Decision heavyDebt = base.debts("3000").decide();
        assertEquals(74, noDebt.assessment().score());
        assertInstanceOf(Decision.Approved.class, noDebt);
        assertEquals(new BigDecimal("36.2"), someDebt.assessment().debtToIncomePercent());
        assertInstanceOf(Decision.NeedsReview.class, someDebt);
        assertEquals(new BigDecimal("44.2"), heavyDebt.assessment().debtToIncomePercent());
        assertInstanceOf(Decision.Declined.class, heavyDebt);
        assertEquals(new BigDecimal("4.2"), heavyDebt.assessment().paymentSharePercent());
    }

    @Test
    void switchingToTheStrictPolicyTurnsAnApprovalIntoAReview() {
        Cases base = Cases.loan().credit(700).years(3);
        assertInstanceOf(Decision.Approved.class, base.policy(Cases.P1).decide());
        assertInstanceOf(Decision.NeedsReview.class, base.policy(Cases.P2).decide());
    }

    @Test
    void aPaymentAt42PercentOfIncomeIsFineUnderP1ButDeniedUnderP2() {
        Cases base = Cases.loan().income("9086").credit(850);
        Decision p1 = base.policy(Cases.P1).decide();
        Decision p2 = base.policy(Cases.P2).decide();
        BigDecimal share = p1.assessment().paymentSharePercent();
        assertTrue(share.compareTo(new BigDecimal("40")) > 0 && share.compareTo(new BigDecimal("45")) <= 0, share.toString());
        assertEquals(new BigDecimal("42.0"), share);
        assertInstanceOf(Decision.Approved.class, p1);
        assertEquals(70, p1.assessment().score());
        assertInstanceOf(Decision.Declined.class, p2);
    }

    @Test
    void termsT2LowerThePaymentAndAllowLoansT1Refuses() {
        Assessment t1 = LoanPolicy.assess(Cases.loan().terms(Cases.T1).build());
        Assessment t2 = LoanPolicy.assess(Cases.loan().terms(Cases.T2).build());
        assertEquals(new BigDecimal("318.00"), t1.monthlyPayment());
        assertEquals(new BigDecimal("311.06"), t2.monthlyPayment());
        assertThrows(InvalidValue.class, () -> Cases.loan().amount("150000").terms(Cases.T1).build());
        assertThrows(InvalidValue.class, () -> Cases.loan().months(72).terms(Cases.T1).build());
        Cases.loan().amount("150000").months(72).income("500000").terms(Cases.T2).build();
    }

    @Test
    void aZeroTaxStateAndATaxedStateGiveDifferentNetIncomeForTheSameGross() {
        for (String noTax : new String[] {"AK", "FL", "NV", "NH", "SD", "TN", "TX", "WA", "WY"}) {
            assertEquals(new BigDecimal("7500.00"), LoanPolicy.assess(Cases.loan().state(noTax).build()).netMonthlyIncome(), noTax);
        }
        assertEquals(new BigDecimal("6843.75"), LoanPolicy.assess(Cases.loan().state("OR").build()).netMonthlyIncome());
    }
}
