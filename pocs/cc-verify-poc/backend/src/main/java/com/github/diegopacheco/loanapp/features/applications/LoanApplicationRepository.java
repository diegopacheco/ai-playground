package com.github.diegopacheco.loanapp.features.applications;

import java.util.List;
import org.springframework.data.repository.ListCrudRepository;

interface LoanApplicationRepository extends ListCrudRepository<LoanApplication, Long> {
    List<LoanApplication> findAllByOrderByIdDesc();
}
