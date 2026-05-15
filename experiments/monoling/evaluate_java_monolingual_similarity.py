import argparse
import csv
from pathlib import Path

import numpy as np
from gensim.models import KeyedVectors
from scipy.stats import spearmanr


def cosine_similarity(model, token_1, token_2):
    v1 = model[token_1]
    v2 = model[token_2]

    norm_1 = np.linalg.norm(v1)
    norm_2 = np.linalg.norm(v2)

    if norm_1 == 0 or norm_2 == 0:
        return None

    return float(np.dot(v1, v2) / (norm_1 * norm_2))


def load_gold_pairs(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Gold file not found: {path}")

    pairs = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        required_columns = {"token_1", "token_2", "score"}
        if not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                f"CSV must contain columns: {required_columns}. "
                f"Found: {reader.fieldnames}"
            )

        for row in reader:
            token_1 = row["token_1"].strip()
            token_2 = row["token_2"].strip()
            score = float(row["score"])

            pairs.append((token_1, token_2, score))

    return pairs


def evaluate(model_path, gold_path, output_path=None):
    print(f"Loading model: {model_path}")
    model = KeyedVectors.load_word2vec_format(model_path, binary=False)

    print(f"Vocab size: {len(model.index_to_key)}")
    print(f"Vector size: {model.vector_size}")

    pairs = load_gold_pairs(gold_path)

    gold_scores = []
    cosine_scores = []

    used_pairs = []
    skipped_pairs = []

    for token_1, token_2, gold_score in pairs:
        token_1_exists = token_1 in model
        token_2_exists = token_2 in model

        if not token_1_exists or not token_2_exists:
            skipped_pairs.append(
                (token_1, token_2, gold_score, token_1_exists, token_2_exists)
            )
            continue

        cosine = cosine_similarity(model, token_1, token_2)

        if cosine is None:
            skipped_pairs.append(
                (token_1, token_2, gold_score, token_1_exists, token_2_exists)
            )
            continue

        gold_scores.append(gold_score)
        cosine_scores.append(cosine)
        used_pairs.append((token_1, token_2, gold_score, cosine))

    if len(used_pairs) < 2:
        raise ValueError("Not enough valid pairs to compute Spearman correlation.")

    rho, p_value = spearmanr(gold_scores, cosine_scores)

    print("\n=== MONOLINGUAL SIMILARITY EXPERIMENT ===")
    print(f"Gold file:     {gold_path}")
    print(f"Model:         {model_path}")
    print(f"Total pairs:   {len(pairs)}")
    print(f"Used pairs:    {len(used_pairs)}")
    print(f"Skipped pairs: {len(skipped_pairs)}")

    print("\n=== SPEARMAN CORRELATION ===")
    print(f"Spearman rho: {rho:.4f}")
    print(f"p-value:      {p_value:.6f}")

    print("\n=== USED PAIRS ===")
    print(f"{'token_1':<15} {'token_2':<15} {'gold':<6} {'cosine':<10}")
    print("-" * 52)

    for token_1, token_2, gold_score, cosine in sorted(
        used_pairs,
        key=lambda x: x[3],
        reverse=True
    ):
        print(f"{token_1:<15} {token_2:<15} {gold_score:<6.1f} {cosine:<10.4f}")

    if skipped_pairs:
        print("\n=== SKIPPED PAIRS ===")
        print(
            f"{'token_1':<15} {'token_2':<15} {'gold':<6} "
            f"{'t1_in_vocab':<12} {'t2_in_vocab':<12}"
        )
        print("-" * 68)

        for token_1, token_2, gold_score, t1_exists, t2_exists in skipped_pairs:
            print(
                f"{token_1:<15} {token_2:<15} {gold_score:<6.1f} "
                f"{str(t1_exists):<12} {str(t2_exists):<12}"
            )

    if output_path:
        save_results(output_path, used_pairs, skipped_pairs, rho, p_value)
        print(f"\nResults saved to: {output_path}")


def save_results(output_path, used_pairs, skipped_pairs, rho, p_value):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"Spearman rho\t{rho:.6f}\n")
        f.write(f"p-value\t{p_value:.6f}\n")
        f.write(f"used_pairs\t{len(used_pairs)}\n")
        f.write(f"skipped_pairs\t{len(skipped_pairs)}\n")
        f.write("\n")

        f.write("USED PAIRS\n")
        f.write("token_1\ttoken_2\tgold_score\tcosine\n")
        for token_1, token_2, gold_score, cosine in used_pairs:
            f.write(f"{token_1}\t{token_2}\t{gold_score}\t{cosine:.6f}\n")

        f.write("\nSKIPPED PAIRS\n")
        f.write("token_1\ttoken_2\tgold_score\ttoken_1_in_vocab\ttoken_2_in_vocab\n")
        for token_1, token_2, gold_score, t1_exists, t2_exists in skipped_pairs:
            f.write(
                f"{token_1}\t{token_2}\t{gold_score}\t"
                f"{t1_exists}\t{t2_exists}\n"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate monolingual Java word similarity using Spearman correlation."
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Path to Java embeddings in word2vec text format."
    )

    parser.add_argument(
        "--gold",
        default="data/eval_monoling/java_similarity_gold.csv",
        help="Path to gold similarity CSV."
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save detailed results."
    )

    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        gold_path=args.gold,
        output_path=args.output
    )


if __name__ == "__main__":
    main()