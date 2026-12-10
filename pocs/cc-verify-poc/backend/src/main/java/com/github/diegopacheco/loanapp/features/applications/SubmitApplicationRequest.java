package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.features.states.StateTaxes;
import com.github.diegopacheco.loanapp.features.versions.ActiveVersions;
import com.github.diegopacheco.loanapp.features.versions.VersionCheck;
import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;

public record SubmitApplicationRequest(String applicantName, String email, String state, BigDecimal annualIncome,
        BigDecimal amount, Integer termMonths, Integer creditScore, BigDecimal monthlyDebts, Integer yearsEmployed,
        CoBorrowerRequest coBorrower, String policyVersion, String termsVersion) {

    Applicant applicant() {
        return new Applicant(applicantName, email);
    }

    LoanCase loanCase(ActiveVersions current) {
        ActiveVersions active = VersionCheck.ensureShown(policyVersion, termsVersion, current);
        CoBorrower partner = coBorrower == null ? null : new CoBorrower(coBorrower.name(), coBorrower.annualIncome());
        return new LoanCase(
                new LoanTerms(amount, required(termMonths, "term"), active.terms()),
                new Household(annualIncome, partner),
                new CreditProfile(required(creditScore, "credit score"), monthlyDebts, required(yearsEmployed, "years at current job")),
                StateTaxes.find(state),
                active.policy());
    }

    private static int required(Integer value, String field) {
        if (value == null) {
            throw new InvalidValue(field + " is required");
        }
        return value;
    }
}
