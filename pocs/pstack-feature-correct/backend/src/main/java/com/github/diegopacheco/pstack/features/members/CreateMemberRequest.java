package com.github.diegopacheco.pstack.features.members;

public record CreateMemberRequest(String name, String email) {
    NewMember toNewMember() {
        return new NewMember(name, new Email(email));
    }
}
