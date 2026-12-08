class AppError(Exception):
    status = 500


class NotFound(AppError):
    status = 404


class Invalid(AppError):
    status = 400


class FixtureBroken(AppError):
    status = 422


class ToolFailed(AppError):
    status = 502
