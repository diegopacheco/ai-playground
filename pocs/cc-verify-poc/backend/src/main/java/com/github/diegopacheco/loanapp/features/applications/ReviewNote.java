package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.platform.InvalidValue;

record ReviewNote(String text) {
    static final int MIN = 10;
    static final int MAX = 300;

    ReviewNote {
        text = text == null ? "" : text.strip();
        if (text.length() < MIN || text.length() > MAX) {
            throw new InvalidValue("review reason must be 10 to 300 characters, say why you approve or reject");
        }
    }
}
