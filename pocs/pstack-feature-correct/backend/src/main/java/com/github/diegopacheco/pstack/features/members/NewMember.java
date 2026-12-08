package com.github.diegopacheco.pstack.features.members;

import com.github.diegopacheco.pstack.platform.Text;

public record NewMember(String name, Email email) {
    public NewMember {
        name = Text.required("name", name);
    }
}
