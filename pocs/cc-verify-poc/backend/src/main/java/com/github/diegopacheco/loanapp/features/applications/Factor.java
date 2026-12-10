package com.github.diegopacheco.loanapp.features.applications;

import org.springframework.data.relational.core.mapping.Table;

@Table("application_factors")
public record Factor(String name, int points, int maxPoints, String detail) {
}
