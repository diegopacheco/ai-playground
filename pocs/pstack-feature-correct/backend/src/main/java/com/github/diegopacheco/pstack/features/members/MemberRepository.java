package com.github.diegopacheco.pstack.features.members;

import org.springframework.data.repository.ListCrudRepository;

interface MemberRepository extends ListCrudRepository<Member, Long> {
}
