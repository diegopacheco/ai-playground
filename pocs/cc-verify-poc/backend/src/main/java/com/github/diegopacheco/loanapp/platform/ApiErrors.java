package com.github.diegopacheco.loanapp.platform;

import java.util.Map;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.dao.OptimisticLockingFailureException;
import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.http.converter.HttpMessageNotReadableException;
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

    @ExceptionHandler(OptimisticLockingFailureException.class)
    ProblemDetail concurrentChange(OptimisticLockingFailureException e) {
        return problem(HttpStatus.CONFLICT, "someone else changed this application at the same time, reload it");
    }

    @ExceptionHandler(HttpMessageNotReadableException.class)
    ProblemDetail unreadable(HttpMessageNotReadableException e) {
        return problem(HttpStatus.BAD_REQUEST, "request body is not valid JSON for this endpoint");
    }

    private ProblemDetail problem(HttpStatus status, String detail) {
        log.warn("request rejected", Map.of("status", status.value(), "detail", detail));
        return ProblemDetail.forStatusAndDetail(status, detail);
    }
}
