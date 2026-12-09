package com.github.diegopacheco.modelgraph.web;

import java.util.Map;

import com.github.diegopacheco.modelgraph.logging.AppLogger;
import com.github.diegopacheco.modelgraph.model.ModelCallFailed;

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
        return ProblemDetail.forStatusAndDetail(HttpStatus.BAD_REQUEST, root(e).getMessage());
    }

    @ExceptionHandler(RuntimeException.class)
    ProblemDetail failure(RuntimeException e) {
        return switch (root(e)) {
            case ModelCallFailed m -> {
                log.error("model call failed", m, Map.of());
                yield ProblemDetail.forStatusAndDetail(HttpStatus.BAD_GATEWAY, m.getMessage());
            }
            case Throwable other -> {
                log.error("request failed", e, Map.of());
                yield ProblemDetail.forStatusAndDetail(HttpStatus.INTERNAL_SERVER_ERROR, other.getMessage());
            }
        };
    }

    private static Throwable root(Throwable e) {
        Throwable current = e;
        while (current.getCause() != null && !(current instanceof ModelCallFailed)) {
            current = current.getCause();
        }
        return current;
    }
}
