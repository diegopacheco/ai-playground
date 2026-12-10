package com.github.diegopacheco.loanapp.features.applications;

import java.math.BigDecimal;

public record CoBorrowerRequest(String name, BigDecimal annualIncome) {
}
