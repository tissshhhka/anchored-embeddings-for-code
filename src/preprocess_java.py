import re


def check_token(token):
    if token in {'.', ',', '{', '}', '[', ']', '(', ')', '"', "'", ':', ';'}:
        return ''

    if re.fullmatch(r"\d+(\.\d+)?", token) is not None:
        return 'NUM'
    return token

def process_file(input_path, output_path):
    with open(output_path, "w", encoding="utf-8") as out_f:
        with open(input_path, "r", encoding="utf-8") as in_f:
            for line in in_f:
                tokens = line.strip().split()
                if not tokens:
                    continue
                tokens = [check_token(t) for t in tokens]
                out_f.write(" ".join(tokens) + "\n")

    print("Done.")



from pathlib import Path

if __name__ == "__main__":
    PROJECT_DIR = Path(__file__).resolve().parents[1]

    process_file(
        input_path=PROJECT_DIR / "data" / "corpora" / "Java_corpus.java",
        output_path=PROJECT_DIR / "data" / "corpora" / "java_corpus.txt"
    )