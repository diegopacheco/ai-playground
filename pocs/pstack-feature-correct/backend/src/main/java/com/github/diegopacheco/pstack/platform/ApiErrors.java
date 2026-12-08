package com.github.diegopacheco.pstack.platform;

import java.util.Map;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;

@RestControllerAdvice
public class ApiErrors {
    private static final AppLogger log = AppLogger.of(ApiErrors.class);

    @ExceptionHandler(AppError.class)
    ProblemDetail appError(AppError e) {
        HttpStatus status = switch (e) {
            case NotFound n -> HttpStatus.NOT_FOUND;
            case InvalidValue i -> HttpStatus.BAD_REQUEST;
            case Rejected r -> HttpStatus.CONFLICT;
        };
        return problem(status, e.getMessage());
    }

    @ExceptionHandler(DuplicateKeyException.class)
    ProblemDetail duplicate(DuplicateKeyException e) {
        return problem(HttpStatus.CONFLICT, "already exists");
    }

    private ProblemDetail problem(HttpStatus status, String detail) {
        log.warn("request rejected", Map.of("status", status.value(), "detail", detail));
        return ProblemDetail.forStatusAndDetail(status, detail);
    }
}
