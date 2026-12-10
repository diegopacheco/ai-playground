package com.github.diegopacheco.loanapp.features.applications;

import java.math.BigDecimal;
import java.util.List;

record Assessment(BigDecimal monthlyPayment, BigDecimal netMonthlyIncome, BigDecimal paymentSharePercent,
        BigDecimal debtToIncomePercent, int score, List<Factor> factors) {
}
