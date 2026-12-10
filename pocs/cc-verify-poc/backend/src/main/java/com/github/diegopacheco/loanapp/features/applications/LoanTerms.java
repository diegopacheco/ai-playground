package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.features.versions.TermsVersion;
import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;

record LoanTerms(BigDecimal amount, int termMonths, TermsVersion version) {
    LoanTerms {
        amount = Money.cents(amount, "amount");
        if (!version.allowsAmount(amount)) {
            throw new InvalidValue("amount must be between " + version.minAmount().toPlainString() + " and "
                    + version.maxAmount().toPlainString() + " under terms " + version.version());
        }
        if (!version.allowsTerm(termMonths)) {
            throw new InvalidValue("term must be between " + version.minTermMonths() + " and " + version.maxTermMonths()
                    + " months under terms " + version.version());
        }
    }
}
