package com.github.diegopacheco.loanapp.features.versions;

import org.springframework.data.repository.CrudRepository;

interface ActiveVersionsRepository extends CrudRepository<ActiveVersionsRow, Integer> {
}
