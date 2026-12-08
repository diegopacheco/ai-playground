package com.github.diegopacheco.pstack.features.books;

import org.springframework.data.repository.ListCrudRepository;

interface BookRepository extends ListCrudRepository<Book, Long> {
}
