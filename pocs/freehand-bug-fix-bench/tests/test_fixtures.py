import pytest

from bench.errors import NotFound
from bench.fixtures import FixtureCatalog
from bench.workspace import Workspace
from tests.fakes import FIXTURES


@pytest.mark.parametrize("fixture", FixtureCatalog(FIXTURES).all(), ids=lambda f: f.id)
def test_every_fixture_starts_broken_or_the_bench_proves_nothing(fixture, tmp_path):
    workspace = Workspace.create(fixture, tmp_path, "w")
    assert not workspace.run_tests().passed


def test_catalog_has_the_three_bugs():
    assert [f.id for f in FixtureCatalog(FIXTURES).all()] == ["bill-splitter", "hotel-nights", "lru-cache"]


def test_unknown_fixture_is_not_found():
    with pytest.raises(NotFound):
        FixtureCatalog(FIXTURES).get("nope")
