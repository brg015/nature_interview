from practice.config import DATA_PATH
from practice.data.loader import iter_abstracts


def main() -> None:
    records = iter_abstracts(DATA_PATH)

    print(f"Loaded {len(records)} abstracts from {DATA_PATH.name}")
    if records:
        first = records[0]
        print(f"First id: {first.id}")
        print(f"First abstract preview: {first.abstract[:200]}")


if __name__ == "__main__":
    main()
