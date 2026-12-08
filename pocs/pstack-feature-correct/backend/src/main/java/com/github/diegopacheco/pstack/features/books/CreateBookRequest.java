package com.github.diegopacheco.pstack.features.books;

public record CreateBookRequest(String isbn, String title, String author) {
    NewBook toNewBook() {
        return new NewBook(new Isbn(isbn), title, author);
    }
}
