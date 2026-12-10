package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.InvalidValue;

record Applicant(String name, String email) {
    Applicant {
        name = name == null ? "" : name.strip();
        email = email == null ? "" : email.strip().toLowerCase();
        if (name.isEmpty() || name.length() > Limits.NAME_MAX) {
            throw new InvalidValue("name is required and must be at most " + Limits.NAME_MAX + " characters");
        }
        if (email.length() > Limits.EMAIL_MAX || !email.matches("[^@\\s]+@[^@\\s]+\\.[^@\\s]+")) {
            throw new InvalidValue("email must look like name@domain.com and be at most " + Limits.EMAIL_MAX + " characters");
        }
    }
}
