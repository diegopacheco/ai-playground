package com.github.diegopacheco.pstack.features.members;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.github.diegopacheco.pstack.platform.InvalidValue;
import org.junit.jupiter.api.Test;

class EmailTest {
    @Test
    void lowercasesSoTheUniqueConstraintCatchesTheSamePersonTwice() {
        assertEquals("ana@library.test", new Email(" Ana@Library.TEST ").value());
    }

    @Test
    void rejectsValuesThatCannotReceiveMail() {
        assertThrows(InvalidValue.class, () -> new Email("ana"));
        assertThrows(InvalidValue.class, () -> new Email("ana@library"));
        assertThrows(InvalidValue.class, () -> new Email("a na@library.test"));
        assertThrows(InvalidValue.class, () -> new Email(null));
    }
}
