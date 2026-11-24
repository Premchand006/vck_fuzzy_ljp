"""M3 - concept inventory loading/validation and freeze (SHA-256)."""
from __future__ import annotations

from dataclasses import dataclass

import yaml

from ..utils.io import ROOT, file_sha256

FORBIDDEN = ["appeal allowed", "appeal dismissed", "remanded", "set aside", "upheld", "acquitted",
             "petition rejected", "dismissed", "allowed"]


@dataclass
class Concept:
    id: str
    group: str
    name: str
    query: str
    hypothesis: str
    definition: str


def load_concepts(file="configs/concepts.yaml") -> list[Concept]:
    with open(ROOT / file, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return [Concept(**c) for c in d["concepts"]]


def validate(concepts: list[Concept]) -> None:
    ids = [c.id for c in concepts]
    assert len(ids) == len(set(ids)), "duplicate concept ids"
    for c in concepts:
        assert c.group in ("G1", "G2"), c.id
        for field in ("name", "query", "hypothesis", "definition"):
            assert getattr(c, field).strip(), (c.id, field)
        h = c.hypothesis.lower()
        for bad in FORBIDDEN:
            assert bad not in h, f"{c.id}: hypothesis verbalises the outcome ('{bad}')"


def concepts_sha() -> str:
    return file_sha256(ROOT / "configs" / "concepts.yaml")


def freeze() -> str:
    sha = concepts_sha()
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "concepts.sha256").write_text(sha + "  configs/concepts.yaml\n")
    return sha


def is_frozen_and_intact() -> bool:
    p = ROOT / "docs" / "concepts.sha256"
    return p.exists() and p.read_text().split()[0] == concepts_sha()


def group_indices(concepts, groups=("G1",)) -> list[int]:
    return [i for i, c in enumerate(concepts) if c.group in groups]
