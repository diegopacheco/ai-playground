package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.features.states.StateTaxes;
import com.github.diegopacheco.loanapp.features.versions.PolicyVersion;
import com.github.diegopacheco.loanapp.features.versions.TermsVersion;
import com.github.diegopacheco.loanapp.features.versions.VersionCatalog;
import java.math.BigDecimal;

final class Cases {
    static final TermsVersion T1 = VersionCatalog.terms("T1");
    static final TermsVersion T2 = VersionCatalog.terms("T2");
    static final PolicyVersion P1 = VersionCatalog.policy("P1");
    static final PolicyVersion P2 = VersionCatalog.policy("P2");

    private String amount = "10000";
    private int months = 36;
    private String income = "90000";
    private CoBorrower coBorrower;
    private String state = "TX";
    private int creditScore = 760;
    private String debts = "0";
    private int years = 6;
    private TermsVersion terms = T1;
    private PolicyVersion policy = P1;

    static Cases loan() {
        return new Cases();
    }

    Cases amount(String value) { amount = value; return this; }
    Cases months(int value) { months = value; return this; }
    Cases income(String value) { income = value; return this; }
    Cases coBorrower(String name, String value) { coBorrower = new CoBorrower(name, new BigDecimal(value)); return this; }
    Cases state(String value) { state = value; return this; }
    Cases credit(int value) { creditScore = value; return this; }
    Cases debts(String value) { debts = value; return this; }
    Cases years(int value) { years = value; return this; }
    Cases terms(TermsVersion value) { terms = value; return this; }
    Cases policy(PolicyVersion value) { policy = value; return this; }

    LoanCase build() {
        return new LoanCase(new LoanTerms(new BigDecimal(amount), months, terms),
                new Household(new BigDecimal(income), coBorrower),
                new CreditProfile(creditScore, new BigDecimal(debts), years), StateTaxes.find(state), policy);
    }

    Decision decide() {
        return LoanPolicy.decide(build());
    }
}
