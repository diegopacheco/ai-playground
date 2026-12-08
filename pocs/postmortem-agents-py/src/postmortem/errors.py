class AppError(Exception):
    status = 500


class Invalid(AppError):
    status = 400


class NotFound(AppError):
    status = 404


class AgentFailed(AppError):
    status = 502
