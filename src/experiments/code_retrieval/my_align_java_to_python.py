import argparse
import numpy as np
from gensim.models import KeyedVectors


def load_anchors(path):
    pairs = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 2:
                continue

            py_tok = parts[0]
            java_tok = parts[1]

            pairs.append((py_tok, java_tok))

    return pairs


def length_normalize(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def build_training_matrices(py_model, java_model, anchors):
    py_vectors = []
    java_vectors = []
    used_pairs = []
    missing_pairs = []

    for py_tok, java_tok in anchors:
        py_ok = py_tok in py_model
        java_ok = java_tok in java_model

        if py_ok and java_ok:
            py_vectors.append(py_model[py_tok])
            java_vectors.append(java_model[java_tok])
            used_pairs.append((py_tok, java_tok))
        else:
            missing_pairs.append((py_tok, java_tok, py_ok, java_ok))

    if not py_vectors:
        raise ValueError("No valid anchor pairs found in both models.")

    py_matrix = np.vstack(py_vectors)
    java_matrix = np.vstack(java_vectors)

    return py_matrix, java_matrix, used_pairs, missing_pairs


def learn_orthogonal_mapping(java_matrix, py_matrix):
    """
    Ищем W, такое что:
        java_matrix @ W ≈ py_matrix

    Решение через orthogonal Procrustes:
        W = U @ Vt
    где:
        U, S, Vt = SVD(java_matrix.T @ py_matrix)
    """
    m = java_matrix.T @ py_matrix
    u, _, vt = np.linalg.svd(m)
    w = u @ vt
    return w


def apply_mapping(java_model, w):
    aligned_vectors = java_model.vectors @ w
    return aligned_vectors


def save_aligned_model(java_model, aligned_vectors, output_path):
    aligned = KeyedVectors(vector_size=java_model.vector_size)

    aligned.add_vectors(
        keys=java_model.index_to_key,
        weights=aligned_vectors
    )

    aligned.save_word2vec_format(output_path, binary=False)


def evaluate_anchor_alignment(py_model, java_model, aligned_vectors, anchors, used_pairs):
    java_word_to_idx = {
        word: i for i, word in enumerate(java_model.index_to_key)
    }

    sims_before = []
    sims_after = []

    for py_tok, java_tok in used_pairs:
        py_vec = py_model[py_tok]

        java_vec_before = java_model[java_tok]

        java_idx = java_word_to_idx[java_tok]
        java_vec_after = aligned_vectors[java_idx]

        py_vec_n = py_vec / max(np.linalg.norm(py_vec), 1e-12)
        before_n = java_vec_before / max(np.linalg.norm(java_vec_before), 1e-12)
        after_n = java_vec_after / max(np.linalg.norm(java_vec_after), 1e-12)

        sims_before.append(float(py_vec_n @ before_n))
        sims_after.append(float(py_vec_n @ after_n))

    print("\n=== ANCHOR ALIGNMENT QUALITY ===")
    print(f"Valid anchor pairs: {len(used_pairs)}")
    print(f"Mean cosine before alignment: {np.mean(sims_before):.4f}")
    print(f"Mean cosine after alignment:  {np.mean(sims_after):.4f}")
    print(f"Median cosine before:         {np.median(sims_before):.4f}")
    print(f"Median cosine after:          {np.median(sims_after):.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Align independently trained Java Word2Vec embeddings to Python Word2Vec space."
    )

    parser.add_argument(
        "--python-model",
        required=True,
        help="Path to source Python embeddings, e.g. models/python_w2v.vec"
    )

    parser.add_argument(
        "--java-model",
        required=True,
        help="Path to independently trained Java embeddings, e.g. models/java_w2v.vec"
    )

    parser.add_argument(
        "--anchors",
        required=True,
        help="Path to Python-Java anchor dictionary, e.g. data/anchors.txt"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path to save aligned Java embeddings, e.g. models/java_w2v_aligned.vec"
    )

    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Length-normalize anchor vectors before learning mapping"
    )

    args = parser.parse_args()

    print("Loading models...")
    py_model = KeyedVectors.load_word2vec_format(args.python_model, binary=False)
    java_model = KeyedVectors.load_word2vec_format(args.java_model, binary=False)

    if py_model.vector_size != java_model.vector_size:
        raise ValueError(
            f"Vector sizes differ: Python={py_model.vector_size}, Java={java_model.vector_size}"
        )

    print("Loading anchors...")
    anchors = load_anchors(args.anchors)

    print("Building training matrices...")
    py_matrix, java_matrix, used_pairs, missing_pairs = build_training_matrices(
        py_model,
        java_model,
        anchors
    )

    print(f"Total anchors: {len(anchors)}")
    print(f"Used anchors: {len(used_pairs)}")
    print(f"Missing anchors: {len(missing_pairs)}")

    if len(used_pairs) < 20:
        print(
            "\nWARNING: Very few anchor pairs were found in both models. "
            "The alignment may be unstable.\n"
        )

    if args.normalize:
        py_matrix = length_normalize(py_matrix)
        java_matrix = length_normalize(java_matrix)

    print("Learning orthogonal mapping...")
    w = learn_orthogonal_mapping(java_matrix, py_matrix)

    print("Applying mapping to all Java vectors...")
    aligned_vectors = apply_mapping(java_model, w)

    print("Evaluating alignment on anchor pairs...")
    evaluate_anchor_alignment(
        py_model=py_model,
        java_model=java_model,
        aligned_vectors=aligned_vectors,
        anchors=anchors,
        used_pairs=used_pairs
    )

    print(f"Saving aligned Java model to {args.output}...")
    save_aligned_model(java_model, aligned_vectors, args.output)

    print("Done.")


if __name__ == "__main__":
    main()