package com.github.diegopacheco.loanapp.features.versions;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;
import java.util.List;
import org.junit.jupiter.api.Test;

class VersionCatalogTest {

    @Test
    void versionIdsAreUniqueSoAStoredIdAlwaysPointsToOneRuleSet() {
        List<String> policies = VersionCatalog.policies().stream().map(PolicyVersion::version).toList();
        List<String> terms = VersionCatalog.terms().stream().map(TermsVersion::version).toList();
        assertEquals(policies.stream().distinct().count(), policies.size());
        assertEquals(terms.stream().distinct().count(), terms.size());
    }

    @Test
    void unknownVersionsAreRefusedInsteadOfFallingBackToADefault() {
        assertThrows(InvalidValue.class, () -> VersionCatalog.policy("P9"));
        assertThrows(InvalidValue.class, () -> VersionCatalog.terms("T9"));
        assertThrows(InvalidValue.class, () -> VersionCatalog.policy(null));
        assertThrows(InvalidValue.class, () -> VersionCatalog.terms("t1"));
    }

    @Test
    void aBrokenPolicyCannotEvenBeCreated() {
        assertThrows(InvalidValue.class, () -> new PolicyVersion("PX", "x", BigDecimal.valueOf(45), 50, 50));
        assertThrows(InvalidValue.class, () -> new PolicyVersion("PX", "x", BigDecimal.valueOf(45), 50, 60));
        assertThrows(InvalidValue.class, () -> new PolicyVersion("PX", "x", BigDecimal.ZERO, 70, 50));
        assertThrows(InvalidValue.class, () -> new PolicyVersion("PX", "x", BigDecimal.valueOf(101), 70, 50));
        assertThrows(InvalidValue.class, () -> new PolicyVersion("PX", "x", BigDecimal.valueOf(45), 101, 50));
        assertThrows(InvalidValue.class, () -> new PolicyVersion("PX", "x", BigDecimal.valueOf(45), 70, -1));
    }

    @Test
    void brokenTermsCannotEvenBeCreated() {
        BigDecimal one = BigDecimal.ONE;
        BigDecimal ten = BigDecimal.TEN;
        assertThrows(InvalidValue.class, () -> new TermsVersion("TX", "x", BigDecimal.ZERO, one, ten, 6, 60));
        assertThrows(InvalidValue.class, () -> new TermsVersion("TX", "x", one, ten, ten, 6, 60));
        assertThrows(InvalidValue.class, () -> new TermsVersion("TX", "x", one, ten, one, 6, 60));
        assertThrows(InvalidValue.class, () -> new TermsVersion("TX", "x", one, one, ten, 60, 60));
        assertThrows(InvalidValue.class, () -> new TermsVersion("TX", "x", one, one, ten, 0, 60));
    }
}
