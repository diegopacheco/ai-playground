package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.github.diegopacheco.loanapp.features.versions.PolicyVersion;
import com.github.diegopacheco.loanapp.platform.InvalidValue;
import com.github.diegopacheco.loanapp.platform.Rejected;
import com.github.diegopacheco.loanapp.support.Property;
import java.math.BigDecimal;
import java.math.RoundingMode;
import org.junit.jupiter.api.Test;

class DecisionPropertyTest {

    @Test
    void everyAcceptedApplicationIsDecidedExactlyByItsPolicyRules() {
        int[] decided = {0};
        Property.forAll(20_000, AcceptedInputFitsTheDatabasePropertyTest::input, in -> {
            LoanCase c;
            try {
                c = in.request().loanCase(in.active());
            } catch (InvalidValue | Rejected expected) {
                return;
            }
            decided[0]++;
            Decision d = LoanPolicy.decide(c);
            Assessment a = d.assessment();
            PolicyVersion p = c.policy();
            assertEquals(a.factors().stream().mapToInt(Factor::points).sum(), a.score());
            assertTrue(a.score() >= 0 && a.score() <= 100);
            a.factors().forEach(f -> assertTrue(f.points() >= 0 && f.points() <= f.maxPoints(), f.name()));
            BigDecimal principalPerMonth = c.terms().amount().divide(BigDecimal.valueOf(c.terms().termMonths()), 2, RoundingMode.DOWN);
            assertTrue(a.monthlyPayment().compareTo(principalPerMonth) >= 0, "the payment must at least repay the principal");
            assertTrue(a.netMonthlyIncome().signum() > 0, "net income can never be 0, the shares divide by it");
            assertTrue(a.debtToIncomePercent().compareTo(a.paymentSharePercent()) >= 0, "all debts include the new payment");
            if (a.paymentSharePercent().compareTo(p.maxPaymentSharePercent()) > 0) {
                assertInstanceOf(Decision.Declined.class, d);
            } else if (a.score() >= p.approveFrom()) {
                assertInstanceOf(Decision.Approved.class, d);
            } else if (a.score() >= p.reviewFrom()) {
                assertInstanceOf(Decision.NeedsReview.class, d);
            } else {
                assertInstanceOf(Decision.Declined.class, d);
            }
            assertTrue(d.reason().endsWith("(policy " + p.version() + ")"));
        });
        assertTrue(decided[0] > 1000, "too few valid cases: " + decided[0]);
    }

    @Test
    void addingACoBorrowerNeverLowersTheScoreOrWorsensTheDecision() {
        Property.forAll(5_000, r -> r.nextLong(1200, 400_000), income -> {
            Decision alone = Cases.loan().income(String.valueOf(income)).decide();
            Decision together = Cases.loan().income(String.valueOf(income)).coBorrower("Bo", "20000").decide();
            assertTrue(together.assessment().score() >= alone.assessment().score());
            assertTrue(rank(together) >= rank(alone), alone.reason() + " vs " + together.reason());
        });
    }

    @Test
    void aHigherStateTaxNeverImprovesTheDecision() {
        Property.forAll(5_000, r -> r.nextLong(1200, 200_000), income -> {
            Decision noTax = Cases.loan().income(String.valueOf(income)).state("TX").decide();
            Decision highTax = Cases.loan().income(String.valueOf(income)).state("OR").decide();
            assertTrue(rank(highTax) <= rank(noTax), noTax.reason() + " vs " + highTax.reason());
        });
    }

    private static int rank(Decision d) {
        return switch (d) {
            case Decision.Declined x -> 0;
            case Decision.NeedsReview x -> 1;
            case Decision.Approved x -> 2;
        };
    }
}
