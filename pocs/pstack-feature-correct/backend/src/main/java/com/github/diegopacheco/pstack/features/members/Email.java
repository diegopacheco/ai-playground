package com.github.diegopacheco.pstack.features.members;

import com.github.diegopacheco.pstack.platform.InvalidValue;
import java.util.Locale;

public record Email(String value) {
    public Email {
        if (value == null || !value.strip().matches("[^@\\s]+@[^@\\s]+\\.[^@\\s]+")) {
            throw new InvalidValue("email must look like name@domain.tld");
        }
        value = value.strip().toLowerCase(Locale.ROOT);
    }
}
