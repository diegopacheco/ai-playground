package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.InvalidValue;

record Applicant(String name, String email) {
    Applicant {
        name = name == null ? "" : name.strip();
        email = email == null ? "" : email.strip().toLowerCase();
        if (name.isEmpty()) {
            throw new InvalidValue("name is required");
        }
        if (!email.matches("[^@\\s]+@[^@\\s]+\\.[^@\\s]+")) {
            throw new InvalidValue("email must look like name@domain.com");
        }
    }
}
