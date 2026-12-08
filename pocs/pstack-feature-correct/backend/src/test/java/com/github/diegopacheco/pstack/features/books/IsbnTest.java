package com.github.diegopacheco.pstack.features.books;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.github.diegopacheco.pstack.platform.InvalidValue;
import org.junit.jupiter.api.Test;

class IsbnTest {
    @Test
    void acceptsAValidIsbn13AndDropsHyphensSoTheSameBookIsStoredOnce() {
        assertEquals("9780134685991", new Isbn("978-0-13-468599-1").value());
    }

    @Test
    void rejectsAWrongCheckDigitBecauseATypoWouldCreateAPhantomBook() {
        assertThrows(InvalidValue.class, () -> new Isbn("9780134685992"));
    }

    @Test
    void rejectsIsbn10AndLettersBecauseOnlyIsbn13IsStored() {
        assertThrows(InvalidValue.class, () -> new Isbn("0134685997"));
        assertThrows(InvalidValue.class, () -> new Isbn("97801346859AB"));
        assertThrows(InvalidValue.class, () -> new Isbn(null));
    }

    @Test
    void newBookRejectsBlankTitleSoTheCatalogNeverShowsEmptyRows() {
        assertThrows(InvalidValue.class, () -> new NewBook(new Isbn("9780134685991"), " ", "Joshua Bloch"));
    }
}
