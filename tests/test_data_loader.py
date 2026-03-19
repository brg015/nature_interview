import uuid
from pathlib import Path

import pytest

from practice.data.loader import iter_abstracts

TEST_OUTPUT_DIR = Path("tests") / "_artifacts"


def _write_test_file(name: str, content: str) -> Path:
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data_file = TEST_OUTPUT_DIR / f"{name}-{uuid.uuid4().hex}.jsonl"
    data_file.write_text(content, encoding="utf-8")
    return data_file


def test_iter_abstracts_loads_valid_records() -> None:
    data_file = _write_test_file(
        "sample",
        '{"id": 1, "abstract": "first abstract"}\n{"id": 2, "abstract": "second abstract"}\n',
    )

    records = iter_abstracts(data_file)

    assert len(records) == 2
    assert records[0].id == 1
    assert records[1].abstract == "second abstract"


def test_iter_abstracts_raises_for_missing_required_fields() -> None:
    data_file = _write_test_file("invalid", '{"id": 1}\n')

    with pytest.raises(ValueError, match="Missing required fields"):
        iter_abstracts(data_file)
