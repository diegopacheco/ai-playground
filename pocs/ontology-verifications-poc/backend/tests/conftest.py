import pytest

from ontology_gate import vocabulary
from ontology_gate.config import PROJECT_ROOT
from ontology_gate.vocabulary import Ontology


@pytest.fixture(scope="session")
def ontology() -> Ontology:
    return vocabulary.load(PROJECT_ROOT / "ontology")
