import json
from pathlib import Path

from practice.schemas import ArxivAbstract


def iter_abstracts(path: Path) -> list[ArxivAbstract]:
    records: list[ArxivAbstract] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            payload = json.loads(line)

            if "id" not in payload or "abstract" not in payload:
                raise ValueError(f"Missing required fields on line {line_number}")

            records.append(
                ArxivAbstract(
                    id=int(payload["id"]),
                    abstract=str(payload["abstract"]).strip(),
                )
            )

    return records
