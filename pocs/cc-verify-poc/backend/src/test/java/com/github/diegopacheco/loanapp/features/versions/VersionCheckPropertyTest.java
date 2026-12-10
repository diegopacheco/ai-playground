package com.github.diegopacheco.loanapp.features.versions;

import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import com.github.diegopacheco.loanapp.platform.Rejected;
import com.github.diegopacheco.loanapp.support.Gen;
import com.github.diegopacheco.loanapp.support.Property;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class VersionCheckPropertyTest {

    record Case(String shownPolicy, String shownTerms, ActiveVersions active) {
    }

    @Test
    void anApplicationIsOnlyDecidedUnderTheExactVersionsTheFormShowed() {
        Property.forAll(20_000, VersionCheckPropertyTest::gen, c -> {
            boolean same = c.active().policy().version().equals(c.shownPolicy()) && c.active().terms().version().equals(c.shownTerms());
            if (c.shownPolicy() == null || c.shownTerms() == null) {
                assertThrows(InvalidValue.class, () -> VersionCheck.ensureShown(c.shownPolicy(), c.shownTerms(), c.active()));
            } else if (same) {
                assertSame(c.active(), VersionCheck.ensureShown(c.shownPolicy(), c.shownTerms(), c.active()));
            } else {
                Rejected e = assertThrows(Rejected.class, () -> VersionCheck.ensureShown(c.shownPolicy(), c.shownTerms(), c.active()));
                assertTrue(e.getMessage().contains("reload"));
            }
        });
    }

    private static Case gen(Random r) {
        ActiveVersions active = new ActiveVersions(Gen.oneOf(r, VersionCatalog.policies()), Gen.oneOf(r, VersionCatalog.terms()));
        List<String> policies = new ArrayList<>(VersionCatalog.policies().stream().map(PolicyVersion::version).toList());
        List<String> terms = new ArrayList<>(VersionCatalog.terms().stream().map(TermsVersion::version).toList());
        policies.addAll(Arrays.asList(null, "", "p1", "P1 ", "P9", Gen.letters(r, 3)));
        terms.addAll(Arrays.asList(null, "", "t1", " T1", "T9", Gen.letters(r, 3)));
        return new Case(Gen.oneOf(r, policies), Gen.oneOf(r, terms), active);
    }
}
