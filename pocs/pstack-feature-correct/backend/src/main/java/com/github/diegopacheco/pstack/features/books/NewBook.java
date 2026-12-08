package com.github.diegopacheco.pstack.features.books;

import com.github.diegopacheco.pstack.platform.Text;

public record NewBook(Isbn isbn, String title, String author) {
    public NewBook {
        title = Text.required("title", title);
        author = Text.required("author", author);
    }
}
