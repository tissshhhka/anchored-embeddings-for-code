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


if __name__ == "__main__":
    process_file(
        input_path="../data/corpora/Python_corpus.py",
        output_path="../data/corpora/python_corpus.txt"
    )