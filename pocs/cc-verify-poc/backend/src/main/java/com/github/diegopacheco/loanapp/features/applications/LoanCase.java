package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.features.states.StateTax;
import com.github.diegopacheco.loanapp.features.versions.PolicyVersion;

record LoanCase(LoanTerms terms, Household household, CreditProfile credit, StateTax state, PolicyVersion policy) {
}
