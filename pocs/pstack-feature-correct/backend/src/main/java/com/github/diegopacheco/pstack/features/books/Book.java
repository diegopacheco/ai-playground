package com.github.diegopacheco.pstack.features.books;

import org.springframework.data.annotation.Id;
import org.springframework.data.relational.core.mapping.Table;

@Table("books")
record Book(@Id Long id, String isbn, String title, String author) {
    Book withId(Long newId) {
        return new Book(newId, isbn, title, author);
    }

    BookView view() {
        return new BookView(id, isbn, title, author);
    }
}
