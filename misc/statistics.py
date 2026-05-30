from pathlib import Path


FILES = [
    "data/corpora/java_low_10.txt",
    "data/corpora/java_low_20.txt",
    "data/corpora/java_low_30.txt",
    "data/corpora/java_low_40.txt",
    "data/corpora/java_low_50.txt",
    "data/corpora/python_corpus.txt"
]


def count_tokens(path):
    path = Path(path)

    if not path.exists():
        print(f"{path}: файл не найден")
        return

    total_lines = 0
    total_tokens = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            if not tokens:
                continue

            total_lines += 1
            total_tokens += len(tokens)

    print(f"{path}")
    print(f"  lines:  {total_lines}")
    print(f"  tokens: {total_tokens}")
    print()


if __name__ == "__main__":
    for file_path in FILES:
        count_tokens(file_path)