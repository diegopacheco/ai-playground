package com.github.diegopacheco.springaiagent.web;

import java.util.Map;

import com.github.diegopacheco.springaiagent.claude.ClaudeCliException;
import com.github.diegopacheco.springaiagent.logging.AppLogger;
import com.github.diegopacheco.springaiagent.rebook.NoRebookingFound;

import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.http.converter.HttpMessageNotReadableException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;

@RestControllerAdvice
public class ApiErrors {

    private static final AppLogger log = AppLogger.of(ApiErrors.class);

    @ExceptionHandler(HttpMessageNotReadableException.class)
    ProblemDetail badRequest(HttpMessageNotReadableException e) {
        return ProblemDetail.forStatusAndDetail(HttpStatus.BAD_REQUEST, rootMessage(e));
    }

    @ExceptionHandler(RuntimeException.class)
    ProblemDetail failure(RuntimeException e) {
        Throwable root = root(e);
        return switch (root) {
            case NoRebookingFound n -> ProblemDetail.forStatusAndDetail(HttpStatus.NOT_FOUND, n.getMessage());
            case ClaudeCliException c -> {
                log.error("claude cli failed", c, Map.of());
                yield ProblemDetail.forStatusAndDetail(HttpStatus.BAD_GATEWAY, c.getMessage());
            }
            default -> {
                log.error("request failed", e, Map.of());
                yield ProblemDetail.forStatusAndDetail(HttpStatus.INTERNAL_SERVER_ERROR, root.getMessage());
            }
        };
    }

    private static Throwable root(Throwable e) {
        Throwable current = e;
        while (current.getCause() != null && !(current instanceof NoRebookingFound)
                && !(current instanceof ClaudeCliException)) {
            current = current.getCause();
        }
        return current;
    }

    private static String rootMessage(Throwable e) {
        return root(e).getMessage();
    }
}
