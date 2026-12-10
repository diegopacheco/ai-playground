package com.github.diegopacheco.loanapp.features.versions;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;
import java.util.List;

public final class VersionCatalog {
    private static final List<TermsVersion> TERMS = List.of(
            new TermsVersion("T1", "Standard: 9% a year, $1,000 to $100,000, 6 to 60 months",
                    new BigDecimal("9.00"), new BigDecimal("1000"), new BigDecimal("100000"), 6, 60),
            new TermsVersion("T2", "Lower rate: 7.5% a year, $1,000 to $150,000, 6 to 72 months",
                    new BigDecimal("7.50"), new BigDecimal("1000"), new BigDecimal("150000"), 6, 72));

    private static final List<PolicyVersion> POLICIES = List.of(
            new PolicyVersion("P1", "Balanced: payment up to 45% of income, approve from 70, review from 50",
                    BigDecimal.valueOf(45), 70, 50),
            new PolicyVersion("P2", "Strict: payment up to 40% of income, approve from 75, review from 60",
                    BigDecimal.valueOf(40), 75, 60));

    private VersionCatalog() {
    }

    public static List<TermsVersion> terms() {
        return TERMS;
    }

    public static List<PolicyVersion> policies() {
        return POLICIES;
    }

    public static TermsVersion terms(String version) {
        return TERMS.stream().filter(t -> t.version().equals(version)).findFirst()
                .orElseThrow(() -> new InvalidValue("unknown terms version " + version));
    }

    public static PolicyVersion policy(String version) {
        return POLICIES.stream().filter(p -> p.version().equals(version)).findFirst()
                .orElseThrow(() -> new InvalidValue("unknown policy version " + version));
    }
}
