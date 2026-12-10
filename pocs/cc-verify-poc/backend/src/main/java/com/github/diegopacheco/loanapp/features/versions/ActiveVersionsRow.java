package com.github.diegopacheco.loanapp.features.versions;

import org.springframework.data.annotation.Id;
import org.springframework.data.relational.core.mapping.Table;

@Table("active_versions")
record ActiveVersionsRow(@Id Integer id, String policyVersion, String termsVersion) {
    static final int SINGLE_ROW = 1;
}
