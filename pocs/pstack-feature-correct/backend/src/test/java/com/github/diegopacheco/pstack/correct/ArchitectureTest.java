package com.github.diegopacheco.pstack.correct;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.tools.Diagnostic;
import javax.tools.DiagnosticCollector;
import javax.tools.JavaCompiler;
import javax.tools.JavaFileObject;
import javax.tools.StandardJavaFileManager;
import javax.tools.ToolProvider;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ArchitectureTest {
    @TempDir
    Path work;

    @Test
    void loansCannotReachIntoTheBooksRepository() throws Exception {
        List<String> errors = compile("""
                package com.github.diegopacheco.pstack.features.loans;

                import com.github.diegopacheco.pstack.features.books.BookRepository;

                class ReachIntoBooks {
                    BookRepository repository;
                }
                """);
        assertTrue(errors.stream().anyMatch(e -> e.contains("BookRepository is not public")), errors.toString());
    }

    @Test
    void loansCannotReachIntoTheMembersRepository() throws Exception {
        List<String> errors = compile("""
                package com.github.diegopacheco.pstack.features.loans;

                import com.github.diegopacheco.pstack.features.members.MemberRepository;

                class ReachIntoMembers {
                    MemberRepository repository;
                }
                """);
        assertTrue(errors.stream().anyMatch(e -> e.contains("MemberRepository is not public")), errors.toString());
    }

    @Test
    void theSupportedWayThroughBookCatalogCompiles() throws Exception {
        List<String> errors = compile("""
                package com.github.diegopacheco.pstack.features.loans;

                import com.github.diegopacheco.pstack.features.books.BookCatalog;

                class UsesCatalog {
                    boolean has(BookCatalog catalog, long id) {
                        return catalog.exists(id);
                    }
                }
                """);
        assertFalse(errors.stream().anyMatch(e -> e.contains("is not public")), errors.toString());
    }

    private List<String> compile(String source) throws Exception {
        Path file = work.resolve("Probe.java");
        Files.writeString(file, source);
        JavaCompiler compiler = ToolProvider.getSystemJavaCompiler();
        DiagnosticCollector<JavaFileObject> diagnostics = new DiagnosticCollector<>();
        try (StandardJavaFileManager files = compiler.getStandardFileManager(diagnostics, null, null)) {
            List<String> options = List.of("-proc:none", "-d", work.toString(),
                    "-cp", "target/classes" + java.io.File.pathSeparator + System.getProperty("java.class.path"));
            compiler.getTask(null, files, diagnostics, options, null, files.getJavaFileObjects(file)).call();
        }
        return diagnostics.getDiagnostics().stream()
                .filter(d -> d.getKind() == Diagnostic.Kind.ERROR)
                .map(d -> d.getMessage(null))
                .toList();
    }
}
