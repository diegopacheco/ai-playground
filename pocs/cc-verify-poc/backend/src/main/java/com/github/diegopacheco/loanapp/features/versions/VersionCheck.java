package com.github.diegopacheco.loanapp.features.versions;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import com.github.diegopacheco.loanapp.platform.Rejected;

public final class VersionCheck {
    private VersionCheck() {
    }

    public static ActiveVersions ensureShown(String shownPolicy, String shownTerms, ActiveVersions active) {
        if (shownPolicy == null || shownTerms == null) {
            throw new InvalidValue("policyVersion and termsVersion are required, send the versions the form showed");
        }
        String nowPolicy = active.policy().version();
        String nowTerms = active.terms().version();
        if (!shownPolicy.equals(nowPolicy) || !shownTerms.equals(nowTerms)) {
            throw new Rejected("the rules changed: the form showed policy " + shownPolicy + " and terms " + shownTerms
                    + " but policy " + nowPolicy + " and terms " + nowTerms + " are active now, reload and submit again");
        }
        return active;
    }
}
