package com.github.diegopacheco.pstack.features.loans;

import org.springframework.data.repository.ListCrudRepository;

interface LoanRepository extends ListCrudRepository<Loan, Long> {
    long countByMemberIdAndReturnedAtIsNull(long memberId);

    boolean existsByBookIdAndReturnedAtIsNull(long bookId);
}
