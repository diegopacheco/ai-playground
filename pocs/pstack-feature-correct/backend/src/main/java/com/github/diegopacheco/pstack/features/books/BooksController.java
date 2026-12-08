package com.github.diegopacheco.pstack.features.books;

import java.util.List;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/books")
public class BooksController {
    private final BookCatalog catalog;

    public BooksController(BookCatalog catalog) {
        this.catalog = catalog;
    }

    @PostMapping
    @ResponseStatus(HttpStatus.CREATED)
    public BookView create(@RequestBody CreateBookRequest request) {
        return catalog.add(request.toNewBook());
    }

    @GetMapping
    public List<BookView> list() {
        return catalog.all();
    }

    @GetMapping("/{id}")
    public BookView get(@PathVariable long id) {
        return catalog.get(id);
    }
}
