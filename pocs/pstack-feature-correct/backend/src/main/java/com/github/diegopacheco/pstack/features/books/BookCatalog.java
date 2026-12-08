package com.github.diegopacheco.pstack.features.books;

import com.github.diegopacheco.pstack.platform.AppLogger;
import com.github.diegopacheco.pstack.platform.NotFound;
import java.util.List;
import java.util.Map;
import org.springframework.stereotype.Service;

@Service
public class BookCatalog {
    private static final AppLogger log = AppLogger.of(BookCatalog.class);
    private final BookRepository repository;

    BookCatalog(BookRepository repository) {
        this.repository = repository;
    }

    public BookView add(NewBook book) {
        Book saved = repository.save(new Book(null, book.isbn().value(), book.title(), book.author()));
        log.info("book added", Map.of("bookId", saved.id()));
        return saved.view();
    }

    public List<BookView> all() {
        return repository.findAll().stream().map(Book::view).toList();
    }

    public BookView get(long id) {
        return repository.findById(id).map(Book::view).orElseThrow(() -> new NotFound("book " + id + " not found"));
    }

    public boolean exists(long id) {
        return repository.existsById(id);
    }
}
