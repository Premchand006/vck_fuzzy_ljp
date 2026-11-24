from pathlib import Path

from src.concepts.inventory import concepts_sha, load_concepts, validate

ROOT = Path(__file__).resolve().parents[1]


def test_concepts_yaml():
    cs = load_concepts()
    validate(cs)
    assert len(cs) == 16
    assert [c.id for c in cs] == [f"C{i:02d}" for i in range(1, 17)]
    assert sum(c.group == "G1" for c in cs) == 12 and sum(c.group == "G2" for c in cs) == 4
    sha_file = ROOT / "docs" / "concepts.sha256"
    if sha_file.exists():  # after freeze, the inventory must be byte-identical
        assert sha_file.read_text().split()[0] == concepts_sha(), "concepts.yaml changed after freeze"
