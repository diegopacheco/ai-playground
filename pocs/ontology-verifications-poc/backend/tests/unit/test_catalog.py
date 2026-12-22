import pytest

from ontology_gate import catalog
from ontology_gate.vocabulary import Ontology


@pytest.mark.parametrize(
    ("comment", "shown"),
    [
        (r"The price.\n\nUsage guidelines", "The price."),
        ("Any kind of [[Thing]], see [notes](/docs/x.html).", "Any kind of Thing, see notes."),
        ('See <a href="#x">the profile</a>.', "See the profile."),
        ("The name of the item.", "The name of the item."),
    ],
    ids=["escaped-newline", "wiki-and-markdown", "html", "plain"],
)
def test_published_comments_read_as_one_clean_sentence(comment: str, shown: str) -> None:
    assert catalog.first_paragraph(comment) == shown


def test_only_the_classes_owl_defines_are_marked_inferred(ontology: Ontology) -> None:
    classes = catalog.build(ontology).classes

    assert [item.id for item in classes if item.inferred] == ["shop:PaidInvoice", "shop:PaidOrder"]
