import os

from granian import Granian
from granian.constants import Interfaces

from seatbook.config import Settings


def main() -> None:
    settings = Settings.from_env(os.environ)
    Granian(
        "seatbook.main:create_app",
        address=settings.host,
        port=settings.port,
        interface=Interfaces.ASGI,
        factory=True,
        workers=1,
    ).serve()


if __name__ == "__main__":
    main()
