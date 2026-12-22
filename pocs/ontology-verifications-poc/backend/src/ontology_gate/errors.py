class AppError(Exception):
    status = 500


class InvalidRequest(AppError):
    status = 400


class NotFound(AppError):
    status = 404


class MethodNotAllowed(AppError):
    status = 405


class NothingChecked(AppError):
    status = 500


class MissingFact(AppError):
    status = 500
