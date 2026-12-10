package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.math.BigDecimal;
import java.util.List;
import org.junit.jupiter.api.Test;

class ScorecardTest {

    @Test
    void creditPointsGrowWithTheBureauScoreAndRoundDownSoNobodyGetsUnearnedPoints() {
        assertEquals(0, Scorecard.creditPoints(300));
        assertEquals(0, Scorecard.creditPoints(313));
        assertEquals(1, Scorecard.creditPoints(314));
        assertEquals(29, Scorecard.creditPoints(700));
        assertEquals(39, Scorecard.creditPoints(849));
        assertEquals(40, Scorecard.creditPoints(850));
        for (int s = 301; s <= 850; s++) {
            assertTrue(Scorecard.creditPoints(s) >= Scorecard.creditPoints(s - 1), "credit points must never drop at " + s);
        }
    }

    @Test
    void debtToIncomeBandsMatchCommonLendingLimitsAtEveryEdge() {
        assertEquals(30, Scorecard.debtPoints(new BigDecimal("0.0")));
        assertEquals(30, Scorecard.debtPoints(new BigDecimal("20.0")));
        assertEquals(20, Scorecard.debtPoints(new BigDecimal("20.1")));
        assertEquals(20, Scorecard.debtPoints(new BigDecimal("36.0")));
        assertEquals(10, Scorecard.debtPoints(new BigDecimal("36.1")));
        assertEquals(10, Scorecard.debtPoints(new BigDecimal("43.0")));
        assertEquals(0, Scorecard.debtPoints(new BigDecimal("43.1")));
        assertEquals(0, Scorecard.debtPoints(new BigDecimal("250.0")));
    }

    @Test
    void jobStabilityRewardsYearsInSteps() {
        assertEquals(0, Scorecard.jobPoints(0));
        assertEquals(5, Scorecard.jobPoints(1));
        assertEquals(10, Scorecard.jobPoints(2));
        assertEquals(10, Scorecard.jobPoints(4));
        assertEquals(15, Scorecard.jobPoints(5));
        assertEquals(15, Scorecard.jobPoints(60));
    }

    @Test
    void shorterLoansScoreHigherBecauseLessCanGoWrong() {
        assertEquals(10, Scorecard.termPoints(6));
        assertEquals(10, Scorecard.termPoints(24));
        assertEquals(5, Scorecard.termPoints(25));
        assertEquals(5, Scorecard.termPoints(48));
        assertEquals(0, Scorecard.termPoints(49));
        assertEquals(0, Scorecard.termPoints(72));
    }

    @Test
    void maxPointsAddUpToExactlyOneHundredSoTheScoreIsAPercentage() {
        List<Factor> factors = Scorecard.factors(Cases.loan().build(), BigDecimal.ZERO);
        assertEquals(100, factors.stream().mapToInt(Factor::maxPoints).sum());
        factors.forEach(f -> assertTrue(f.points() >= 0 && f.points() <= f.maxPoints(), f.name()));
    }

    @Test
    void theBestPossibleApplicantScoresOneHundredAndTheWorstScoresZero() {
        LoanCase best = Cases.loan().credit(850).years(5).months(24).coBorrower("Bo", "50000").build();
        assertEquals(100, LoanPolicy.assess(best).score());
        LoanCase worst = Cases.loan().amount("50000").months(60).income("20000").credit(300).years(0).debts("5000").build();
        assertEquals(0, LoanPolicy.assess(worst).score());
    }

    @Test
    void everyFactorExplainsItselfWithTheNumbersThatDroveIt() {
        Assessment a = LoanPolicy.assess(Cases.loan().credit(700).years(3).debts("2400").build());
        List<String> details = a.factors().stream().map(Factor::detail).toList();
        assertEquals(List.of("Credit score", "Debt to income", "Job stability", "Loan term", "Co-borrower"),
                a.factors().stream().map(Factor::name).toList());
        assertTrue(details.get(0).contains("700"));
        assertTrue(details.get(1).contains("36.2%"));
        assertTrue(details.get(2).contains("3 years"));
        assertTrue(details.get(3).contains("36 months"));
        assertEquals("no co-borrower", details.get(4));
        Assessment oneYear = LoanPolicy.assess(Cases.loan().years(1).build());
        assertTrue(oneYear.factors().get(2).detail().startsWith("1 year at"), oneYear.factors().get(2).detail());
    }
}
