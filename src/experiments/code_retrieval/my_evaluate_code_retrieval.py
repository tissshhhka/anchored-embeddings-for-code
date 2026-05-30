import argparse
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
from gensim.models import KeyedVectors
from tqdm import tqdm


JAVA_PUNCT = {
    ".", ",", "{", "}", "[", "]", "(", ")", '"', "'", ":", ";"
}


def preprocess_java_token(token: str):
    if token in JAVA_PUNCT:
        return None

    if re.fullmatch(r"\d+(\.\d+)?", token) is not None:
        return "NUM"

    return token


def tokenize_java(code: str) -> list[str]:
    tokens = code.strip().split()
    tokens = [preprocess_java_token(t) for t in tokens]
    tokens = [t for t in tokens if t is not None]
    return tokens


def tokenize_python(code: str) -> list[str]:
    return code.strip().split()




def parse_problem_id(map_line: str) -> str:
    """
    Пример строки:
        10109-Java-2
        10203-Python-14

    Возвращает:
        10109
        10203
    """
    map_line = map_line.strip()

    match = re.match(r"^(.*?)-(Java|Python)-\d+$", map_line)
    if not match:
        raise ValueError(f"Cannot parse map line: {map_line}")

    return match.group(1)


def load_snippets(code_path: str, map_path: str) -> OrderedDict:
    """
    Читает code file и соответствующий map file.
    Каждая строка map file соответствует строке code file.

    Возвращает:
        OrderedDict:
            problem_id -> полный сниппет в виде строки
    """
    code_path = Path(code_path)
    map_path = Path(map_path)

    if not code_path.exists():
        raise FileNotFoundError(f"Code file not found: {code_path}")

    if not map_path.exists():
        raise FileNotFoundError(f"Map file not found: {map_path}")

    snippets = OrderedDict()

    with open(code_path, "r", encoding="utf-8") as code_f, \
         open(map_path, "r", encoding="utf-8") as map_f:

        code_lines = code_f.readlines()
        map_lines = map_f.readlines()

    if len(code_lines) != len(map_lines):
        raise ValueError(
            f"Code file and map file have different number of lines:\n"
            f"{code_path}: {len(code_lines)} lines\n"
            f"{map_path}: {len(map_lines)} lines"
        )

    for code_line, map_line in zip(code_lines, map_lines):
        problem_id = parse_problem_id(map_line)

        code_line = code_line.strip()
        if not code_line:
            continue

        if problem_id not in snippets:
            snippets[problem_id] = []

        snippets[problem_id].append(code_line)

    # объединяем строки одного сниппета
    snippets = OrderedDict(
        (pid, " ".join(lines))
        for pid, lines in snippets.items()
    )

    return snippets


def tokenize(code: str) -> list[str]:
    """
    XLCoST tok-файлы уже токенизированы, поэтому достаточно split().
    Важно: preprocessing здесь должен быть согласован с preprocessing моделей.
    """
    return code.strip().split()


def snippet_vector(tokens: list[str], model: KeyedVectors) -> np.ndarray | None:
    """
    Усредняет векторы всех токенов сниппета.
    OOV-токены пропускаются.
    """
    vectors = []

    for tok in tokens:
        if tok in model:
            vectors.append(model[tok])

    if not vectors:
        return None

    return np.mean(vectors, axis=0)


def normalize_matrix(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def build_snippet_matrix(
    snippets: OrderedDict,
    model: KeyedVectors,
    label: str,
    tokenizer
):
    """
    Возвращает:
        ids: problem_id сниппетов, для которых удалось построить вектор
        matrix: матрица усреднённых векторов
        coverage_info: статистика покрытия токенов
    """
    ids = []
    vectors = []

    total_tokens = 0
    known_tokens = 0
    skipped_snippets = 0

    for problem_id, code in tqdm(snippets.items(), desc=f"Vectorizing {label}"):
        tokens = tokenizer(code)

        total_tokens += len(tokens)
        known_tokens += sum(1 for t in tokens if t in model)

        vec = snippet_vector(tokens, model)

        if vec is None:
            skipped_snippets += 1
            continue

        ids.append(problem_id)
        vectors.append(vec)

    if not vectors:
        raise ValueError(f"No snippet vectors were created for {label}")

    matrix = np.vstack(vectors)
    matrix = normalize_matrix(matrix)

    coverage = known_tokens / total_tokens if total_tokens else 0.0

    coverage_info = {
        "total_tokens": total_tokens,
        "known_tokens": known_tokens,
        "token_coverage": coverage,
        "skipped_snippets": skipped_snippets,
    }

    return ids, matrix, coverage_info


def evaluate_retrieval(
    py_ids: list[str],
    py_matrix: np.ndarray,
    java_ids: list[str],
    java_matrix: np.ndarray,
    top_k_values=(1, 5, 10),
    save_predictions_path: str | None = None
):
    """
    Для каждого Python-сниппета ищет ближайшие Java-сниппеты.
    Правильным считается Java-сниппет с тем же problem_id.
    """
    java_id_to_index = {pid: i for i, pid in enumerate(java_ids)}

    valid_queries = []
    valid_py_vectors = []

    for i, pid in enumerate(py_ids):
        if pid in java_id_to_index:
            valid_queries.append(pid)
            valid_py_vectors.append(py_matrix[i])

    if not valid_queries:
        raise ValueError("No matching Python-Java problem_id pairs found.")

    valid_py_vectors = np.vstack(valid_py_vectors)

    # cosine similarity, так как матрицы уже нормализованы
    similarity = valid_py_vectors @ java_matrix.T

    hits = {k: 0 for k in top_k_values}
    reciprocal_ranks = []

    prediction_rows = []

    for query_idx, problem_id in enumerate(tqdm(valid_queries, desc="Retrieval")):
        sims = similarity[query_idx]

        # индексы Java-сниппетов по убыванию близости
        ranked_indices = np.argsort(-sims)

        gold_index = java_id_to_index[problem_id]

        # rank начинается с 1
        rank = int(np.where(ranked_indices == gold_index)[0][0]) + 1
        reciprocal_ranks.append(1.0 / rank)

        for k in top_k_values:
            if rank <= k:
                hits[k] += 1

        top10 = ranked_indices[:10]
        prediction_rows.append({
            "problem_id": problem_id,
            "gold_rank": rank,
            "top10": [java_ids[i] for i in top10],
            "top10_scores": [float(sims[i]) for i in top10],
        })

    n = len(valid_queries)

    metrics = {
        f"acc@{k}": hits[k] / n
        for k in top_k_values
    }

    metrics["mrr"] = float(np.mean(reciprocal_ranks))
    metrics["num_queries"] = n

    if save_predictions_path:
        save_predictions(prediction_rows, save_predictions_path)

    return metrics


def save_predictions(rows, path: str):
    """
    Сохраняет подробные результаты retrieval в TSV.
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write("problem_id\tgold_rank\ttop10\ttop10_scores\n")

        for row in rows:
            top10 = ",".join(row["top10"])
            scores = ",".join(f"{s:.6f}" for s in row["top10_scores"])

            f.write(
                f"{row['problem_id']}\t"
                f"{row['gold_rank']}\t"
                f"{top10}\t"
                f"{scores}\n"
            )


def print_coverage(name: str, coverage: dict):
    print(f"\n=== {name} TOKEN COVERAGE ===")
    print(f"Total tokens:   {coverage['total_tokens']}")
    print(f"Known tokens:   {coverage['known_tokens']}")
    print(f"Coverage:       {coverage['token_coverage']:.2%}")
    print(f"Skipped snippets: {coverage['skipped_snippets']}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Python-to-Java code retrieval using averaged token embeddings."
    )

    parser.add_argument("--python-code", required=True, help="Path to val Python code file")
    parser.add_argument("--java-code", required=True, help="Path to val Java code file")

    parser.add_argument("--python-map", required=True, help="Path to val-Python-map.jsonl")
    parser.add_argument("--java-map", required=True, help="Path to val-Java-map.jsonl")

    parser.add_argument("--python-model", required=True, help="Path to Python .vec model")
    parser.add_argument("--java-model", required=True, help="Path to Java .vec model")

    parser.add_argument(
        "--predictions-out",
        default=None,
        help="Optional path to save detailed predictions TSV"
    )

    parser.add_argument(
        "--mode",
        choices=["anchored", "baseline"],
        default="anchored",
        help="Use 'anchored' for python_w2v + java_anchored. "
             "Use 'baseline' only if spaces are aligned."
    )

    args = parser.parse_args()

    if args.mode == "baseline":
        print(
            "\nWARNING: Baseline mode is valid only if Python and Java embeddings "
            "are in the same vector space. If java_model was trained independently, "
            "cross-language cosine similarity is not methodologically valid.\n"
        )

    print("Loading snippets...")
    py_snippets = load_snippets(args.python_code, args.python_map)
    java_snippets = load_snippets(args.java_code, args.java_map)

    print(f"Python snippets: {len(py_snippets)}")
    print(f"Java snippets:   {len(java_snippets)}")

    common_ids = set(py_snippets.keys()) & set(java_snippets.keys())
    print(f"Common problem ids: {len(common_ids)}")

    if not common_ids:
        raise ValueError("No common problem ids between Python and Java maps.")

    print("\nLoading models...")
    py_model = KeyedVectors.load_word2vec_format(args.python_model, binary=False)
    java_model = KeyedVectors.load_word2vec_format(args.java_model, binary=False)

    print("Python model vocab:", len(py_model.index_to_key))
    print("Java model vocab:  ", len(java_model.index_to_key))
    print("Vector size:", py_model.vector_size)

    if py_model.vector_size != java_model.vector_size:
        raise ValueError(
            f"Vector sizes differ: Python={py_model.vector_size}, Java={java_model.vector_size}"
        )

    py_ids, py_matrix, py_cov = build_snippet_matrix(
        py_snippets,
        py_model,
        label="Python",
        tokenizer=tokenize_python
    )

    java_ids, java_matrix, java_cov = build_snippet_matrix(
        java_snippets,
        java_model,
        label="Java",
        tokenizer=tokenize_java
    )

    print_coverage("PYTHON", py_cov)
    print_coverage("JAVA", java_cov)

    print("\nEvaluating retrieval...")
    metrics = evaluate_retrieval(
        py_ids=py_ids,
        py_matrix=py_matrix,
        java_ids=java_ids,
        java_matrix=java_matrix,
        top_k_values=(1, 5, 10),
        save_predictions_path=args.predictions_out,
    )

    print("\n=== RETRIEVAL METRICS ===")
    print(f"Queries: {metrics['num_queries']}")
    print(f"Acc@1:  {metrics['acc@1']:.4f}")
    print(f"Acc@5:  {metrics['acc@5']:.4f}")
    print(f"Acc@10: {metrics['acc@10']:.4f}")
    print(f"MRR:    {metrics['mrr']:.4f}")

    if args.predictions_out:
        print(f"\nDetailed predictions saved to: {args.predictions_out}")


if __name__ == "__main__":
    main()