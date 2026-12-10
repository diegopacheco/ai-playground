package com.github.diegopacheco.loanapp.platform;

public sealed abstract class AppError extends RuntimeException permits NotFound, InvalidValue, Rejected {
    protected AppError(String message) {
        super(message);
    }
}
