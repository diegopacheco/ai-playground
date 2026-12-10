package com.github.diegopacheco.loanapp.features.versions;

import java.util.List;

public record VersionsView(String activePolicy, String activeTerms, List<PolicyVersion> policies,
        List<TermsVersion> terms) {
    static VersionsView of(ActiveVersions active) {
        return new VersionsView(active.policy().version(), active.terms().version(), VersionCatalog.policies(),
                VersionCatalog.terms());
    }
}
