from gensim.models import KeyedVectors
import numpy as np


PY_MODEL_PATH = "../backup/models/python_w2v.vec"
JAVA_MODEL_PATH = "../backup/models/java_anchored_10.vec"
ANCHORS_PATH = "../data/anchors.txt"


IMPORTANT_JAVA_TOKENS = [
    "for", "if", "else", "while", "return", "class", "static", "int",
    "println", "print", "System", "out",
    "length", "Math", "max", "min", "pow",
    "ArrayList", "HashMap", "add", "remove", "contains"
]


def load_model(path):
    print(f"Loading {path}...")
    return KeyedVectors.load_word2vec_format(path, binary=False)


def load_anchors(path):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                pairs.append((parts[0], parts[1]))
    return pairs


def print_basic_info(model, name):
    print(f"\n=== {name}: BASIC INFO ===")
    print("Vocab size:", len(model.index_to_key))
    print("Vector size:", model.vector_size)

    norms = np.linalg.norm(model.vectors, axis=1)
    print("Min norm:", norms.min())
    print("Max norm:", norms.max())
    print("Mean norm:", norms.mean())

    if np.isnan(norms).any():
        print("WARNING: NaN found in vector norms")
    if norms.min() == 0:
        print("WARNING: zero vector found")


def check_tokens(model, tokens):
    print("\n=== IMPORTANT JAVA TOKEN CHECK ===")
    present = []
    missing = []

    for token in tokens:
        if token in model:
            present.append(token)
        else:
            missing.append(token)

    print(f"Present: {len(present)}/{len(tokens)}")
    print("Present tokens:", present)
    print("Missing tokens:", missing)


def print_nearest_neighbors(model, tokens, topn=10):
    print("\n=== NEAREST NEIGHBORS IN JAVA ANCHORED MODEL ===")

    for token in tokens:
        print(f"\nToken: {token}")

        if token not in model:
            print("  not in vocab")
            continue

        for word, score in model.most_similar(token, topn=topn):
            print(f"  {word:25s} {score:.4f}")


def evaluate_anchor_coverage(py_model, java_model, anchors):
    print("\n=== ANCHOR COVERAGE ===")

    total = len(anchors)
    src_present = 0
    tgt_present = 0
    both_present = 0

    missing_examples = []

    for src, tgt in anchors:
        src_ok = src in py_model
        tgt_ok = tgt in java_model

        if src_ok:
            src_present += 1
        if tgt_ok:
            tgt_present += 1
        if src_ok and tgt_ok:
            both_present += 1
        else:
            if len(missing_examples) < 20:
                missing_examples.append((src, tgt, src_ok, tgt_ok))

    print(f"Total anchors: {total}")
    print(f"Source present: {src_present}/{total} ({src_present / total:.2%})")
    print(f"Target present: {tgt_present}/{total} ({tgt_present / total:.2%})")
    print(f"Both present:   {both_present}/{total} ({both_present / total:.2%})")

    if missing_examples:
        print("\nMissing examples:")
        for src, tgt, src_ok, tgt_ok in missing_examples:
            print(f"  {src:20s} -> {tgt:25s} | src={src_ok}, tgt={tgt_ok}")


def evaluate_anchor_similarity(py_model, java_model, anchors):
    print("\n=== ANCHOR COSINE SIMILARITY ===")

    sims = []
    examples = []

    for src, tgt in anchors:
        if src in py_model and tgt in java_model:
            sim = float(np.dot(py_model[src], java_model[tgt]) /
                        (np.linalg.norm(py_model[src]) * np.linalg.norm(java_model[tgt])))
            sims.append(sim)
            examples.append((src, tgt, sim))

    if not sims:
        print("No valid anchor pairs found.")
        return

    sims = np.array(sims)

    print("Valid pairs:", len(sims))
    print("Mean cosine:", sims.mean())
    print("Median cosine:", np.median(sims))
    print("Min cosine:", sims.min())
    print("Max cosine:", sims.max())

    print("\nTop 10 best aligned anchors:")
    for src, tgt, sim in sorted(examples, key=lambda x: x[2], reverse=True)[:10]:
        print(f"  {src:20s} -> {tgt:25s} {sim:.4f}")

    print("\nTop 10 worst aligned anchors:")
    for src, tgt, sim in sorted(examples, key=lambda x: x[2])[:10]:
        print(f"  {src:20s} -> {tgt:25s} {sim:.4f}")


def retrieval_test(py_model, java_model, anchors, topn=10):
    """
    Для каждого Python-токена из anchors ищем ближайшие Java-токены.
    Проверяем, входит ли правильный Java-токен в top-k.
    """
    print("\n=== CROSS-LINGUAL RETRIEVAL TEST ===")

    valid = [(src, tgt) for src, tgt in anchors if src in py_model and tgt in java_model]

    if not valid:
        print("No valid anchor pairs for retrieval.")
        return

    hits_at_1 = 0
    hits_at_5 = 0
    hits_at_10 = 0

    detailed_examples = []

    java_words = java_model.index_to_key
    java_vectors = java_model.vectors
    java_norms = np.linalg.norm(java_vectors, axis=1, keepdims=True)
    java_vectors_normed = java_vectors / np.maximum(java_norms, 1e-12)

    for src, tgt in valid:
        query = py_model[src]
        query = query / max(np.linalg.norm(query), 1e-12)

        sims = java_vectors_normed @ query
        top_idx = np.argsort(-sims)[:topn]
        predicted = [java_words[i] for i in top_idx]

        if predicted[0] == tgt:
            hits_at_1 += 1
        if tgt in predicted[:5]:
            hits_at_5 += 1
        if tgt in predicted[:10]:
            hits_at_10 += 1

        if len(detailed_examples) < 15:
            detailed_examples.append((src, tgt, predicted[:5]))

    n = len(valid)

    print(f"Valid anchor queries: {n}")
    print(f"Hits@1:  {hits_at_1}/{n} ({hits_at_1 / n:.2%})")
    print(f"Hits@5:  {hits_at_5}/{n} ({hits_at_5 / n:.2%})")
    print(f"Hits@10: {hits_at_10}/{n} ({hits_at_10 / n:.2%})")

    print("\nExamples:")
    for src, tgt, predicted in detailed_examples:
        print(f"  {src:15s} expected: {tgt:20s} predicted top5: {predicted}")


def main():
    py_model = load_model(PY_MODEL_PATH)
    java_model = load_model(JAVA_MODEL_PATH)
    anchors = load_anchors(ANCHORS_PATH)

    print_basic_info(java_model, "JAVA ANCHORED")
    check_tokens(java_model, IMPORTANT_JAVA_TOKENS)

    print_nearest_neighbors(
        java_model,
        tokens=[
            "for", "if", "return",
            "println", "length",
            "Math", "max",
            "ArrayList", "add",
            "HashMap", "contains"
        ],
        topn=10
    )

    evaluate_anchor_coverage(py_model, java_model, anchors)
    evaluate_anchor_similarity(py_model, java_model, anchors)
    retrieval_test(py_model, java_model, anchors, topn=10)


if __name__ == "__main__":
    main()