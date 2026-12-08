package com.github.diegopacheco.pstack.features.members;

import org.springframework.data.annotation.Id;
import org.springframework.data.relational.core.mapping.Table;

@Table("members")
record Member(@Id Long id, String name, String email) {
    Member withId(Long newId) {
        return new Member(newId, name, email);
    }

    MemberView view() {
        return new MemberView(id, name, email);
    }
}
