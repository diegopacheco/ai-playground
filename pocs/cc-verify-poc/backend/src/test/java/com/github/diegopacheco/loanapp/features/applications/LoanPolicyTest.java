package com.github.diegopacheco.loanapp.features.applications;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.github.diegopacheco.loanapp.features.versions.PolicyVersion;
import java.math.BigDecimal;
import java.util.List;
import org.junit.jupiter.api.Test;

class LoanPolicyTest {

    @Test
    void underPolicyP1ScoreBandsSplitExactlyAt70And50() {
        assertInstanceOf(Decision.Approved.class, judge(70, "10.0", Cases.P1));
        assertInstanceOf(Decision.NeedsReview.class, judge(69, "10.0", Cases.P1));
        assertInstanceOf(Decision.NeedsReview.class, judge(50, "10.0", Cases.P1));
        assertInstanceOf(Decision.Declined.class, judge(49, "10.0", Cases.P1));
    }

    @Test
    void underPolicyP2TheSameScoresAreTreatedStricter() {
        assertInstanceOf(Decision.NeedsReview.class, judge(74, "10.0", Cases.P2));
        assertInstanceOf(Decision.Approved.class, judge(75, "10.0", Cases.P2));
        assertInstanceOf(Decision.Declined.class, judge(59, "10.0", Cases.P2));
        assertInstanceOf(Decision.NeedsReview.class, judge(60, "10.0", Cases.P2));
    }

    @Test
    void anUnaffordablePaymentIsDeniedEvenWithAPerfectScore() {
        assertInstanceOf(Decision.Approved.class, judge(100, "45.0", Cases.P1));
        Decision d = judge(100, "45.1", Cases.P1);
        assertInstanceOf(Decision.Declined.class, d);
        assertTrue(d.reason().contains("whatever the score"), d.reason());
        assertInstanceOf(Decision.Approved.class, judge(100, "40.0", Cases.P2));
        assertInstanceOf(Decision.Declined.class, judge(100, "40.1", Cases.P2));
    }

    @Test
    void everyReasonNamesThePolicyVersionSoOldDecisionsCanBeTracedAfterASwitch() {
        assertTrue(judge(80, "10.0", Cases.P1).reason().endsWith("(policy P1)"));
        assertTrue(judge(80, "10.0", Cases.P2).reason().endsWith("(policy P2)"));
        assertTrue(judge(10, "99.0", Cases.P2).reason().contains("40% limit"));
    }

    private static Decision judge(int score, String sharePercent, PolicyVersion policy) {
        Assessment a = new Assessment(new BigDecimal("318.00"), new BigDecimal("7000.00"), new BigDecimal(sharePercent),
                new BigDecimal(sharePercent), score, List.of());
        return LoanPolicy.judge(a, policy, "TX");
    }
}
