import csv
import json
import random
import re
import subprocess
import sys
from pathlib import Path


PYTHON = sys.executable


# Main settings


SIZES = [10, 20, 30, 40, 50]
SEED = 42

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
CORPORA_DIR = DATA_DIR / "corpora"
MODELS_DIR = PROJECT_DIR / "models"
OUTPUTS_DIR = PROJECT_DIR / "outputs" / "corpus_size_experiments"
LOGS_DIR = OUTPUTS_DIR / "logs"
CONFIGS_DIR = OUTPUTS_DIR / "configs"

SRC_DIR = PROJECT_DIR / "src"
EXPERIMENTS_DIR = PROJECT_DIR / "experiments"

PYTHON_MODEL = MODELS_DIR / "python_w2v.vec"
ANCHORS = DATA_DIR / "anchors.txt"

FULL_JAVA_CORPUS = CORPORA_DIR / "java_corpus.txt"

EVAL_PY_CODE = DATA_DIR / "eval_biling" / "val-Java-Python-tok.py"
EVAL_JAVA_CODE = DATA_DIR / "eval_biling" / "val-Java-Python-tok.java"
EVAL_PY_MAP = DATA_DIR / "eval_biling" / "val-Python-map.jsonl"
EVAL_JAVA_MAP = DATA_DIR / "eval_biling" / "val-Java-map.jsonl"

MONOLING_GOLD = DATA_DIR / "eval_monoling" / "java_similarity_gold.csv"

SUMMARY_CSV = OUTPUTS_DIR / "summary.csv"



# Utilities


def ensure_dirs():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CORPORA_DIR.mkdir(parents=True, exist_ok=True)


def run_command(command: str, log_path: Path) -> str:
    """
    Запускает команду, печатает вывод в консоль
    и сохраняет stdout/stderr в log-файл.
    """
    print("\n" + "=" * 90)
    print("RUNNING:")
    print(command)
    print("=" * 90 + "\n")

    process = subprocess.Popen(
        command,
        shell=True,
        cwd=PROJECT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    output_lines = []

    with open(log_path, "w", encoding="utf-8") as log_f:
        for line in process.stdout:
            print(line, end="")
            log_f.write(line)
            output_lines.append(line)

    process.wait()

    if process.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {process.returncode}\n"
            f"Command: {command}\n"
            f"Log: {log_path}"
        )

    return "".join(output_lines)


def check_required_files():
    required = [
        PYTHON_MODEL,
        ANCHORS,
        EVAL_PY_CODE,
        EVAL_JAVA_CODE,
        EVAL_PY_MAP,
        EVAL_JAVA_MAP,
        MONOLING_GOLD,
        SRC_DIR / "preprocess_python.py",
        SRC_DIR / "preprocess_java.py",
        SRC_DIR / "train_embeddings.py",
        PROJECT_DIR / "run_experiment.py",
        EXPERIMENTS_DIR / "code_retrieval" / "my_evaluate_code_retrieval.py",
        EXPERIMENTS_DIR / "monoling" / "evaluate_java_monolingual_similarity.py",
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing required files:\n" + "\n".join(missing)
        )


def remove_if_exists(path: Path):
    if path.exists():
        if path.is_file():
            path.unlink()
        else:
            raise ValueError(f"Expected file, got directory: {path}")


def create_low_resource_corpus(input_path: Path, output_path: Path, percent: int, seed: int = 42):
    """
    Создаёт малоресурсный Java-корпус:
    берёт percent% строк из полного корпуса без повторений.
    Порядок строк сохраняется.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    if not lines:
        raise ValueError(f"Empty corpus: {input_path}")

    n_total = len(lines)
    n_keep = max(1, int(n_total * percent / 100))

    rng = random.Random(seed + percent)
    selected_indices = sorted(rng.sample(range(n_total), n_keep))

    with open(output_path, "w", encoding="utf-8") as out_f:
        for idx in selected_indices:
            out_f.write(lines[idx])

    print(
        f"Created {output_path}: "
        f"{n_keep}/{n_total} lines ({percent}%)"
    )


def create_anchor_config(
    percent: int,
    java_low_path: Path,
    java_anchored_path: Path,
    python_java_anchored_path: Path,
) -> Path:
    """
    Создаёт JSON-конфиг для run_experiment.py.
    Важно:
    - tgt_emb_name: Java-only anchored модель;
    - tgt_model_new_name: общий Python+Java файл.
    """
    config = {
        "experiments": [
            {
                "src_model_file": str(PYTHON_MODEL),
                "tgt_model_training_data": str(java_low_path),
                "tgt_model_new_name": str(python_java_anchored_path),
                "embedding_type_cbow_or_sg": "sg",
                "vector_dim": 300,
                "vector_count": 50000,
                "save_tgt_embeddings_without_concat": True,
                "tgt_emb_name": str(java_anchored_path),
                "fixed": 1,
                "top_vocab": -1,
                "refine_it": 0,
                "refine_top_n": 3,
                "min_sim": -100.0,
                "max_sim": 100.0,
                "train_dico": [
                    str(ANCHORS)
                ]
            }
        ]
    }

    config_path = CONFIGS_DIR / f"anchor_experiment_{percent}.json"

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    return config_path


def parse_retrieval_metrics(output: str) -> dict:
    patterns = {
        "queries": r"Queries:\s+(\d+)",
        "acc@1": r"Acc@1:\s+([0-9.]+)",
        "acc@5": r"Acc@5:\s+([0-9.]+)",
        "acc@10": r"Acc@10:\s+([0-9.]+)",
        "mrr": r"MRR:\s+([0-9.]+)",
    }

    metrics = {}

    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if match:
            value = match.group(1)
            metrics[key] = int(value) if key == "queries" else float(value)
        else:
            metrics[key] = None

    return metrics


def parse_monoling_metrics(output: str) -> dict:
    patterns = {
        "mono_total_pairs": r"Total pairs:\s+(\d+)",
        "mono_used_pairs": r"Used pairs:\s+(\d+)",
        "mono_skipped_pairs": r"Skipped pairs:\s+(\d+)",
        "spearman_rho": r"Spearman rho:\s+([-0-9.]+)",
        "p_value": r"p-value:\s+([0-9.eE-]+)",
    }

    metrics = {}

    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if match:
            value = match.group(1)
            if key in {"mono_total_pairs", "mono_used_pairs", "mono_skipped_pairs"}:
                metrics[key] = int(value)
            else:
                metrics[key] = float(value)
        else:
            metrics[key] = None

    return metrics


def parse_vocab_size(output: str):
    match = re.search(r"Vocab size:\s+(\d+)", output)
    if match:
        return int(match.group(1))
    return None


def write_summary(rows: list[dict]):
    if not rows:
        return

    fieldnames = [
        "percent",
        "model_type",
        "java_model",
        "java_vocab_size",
        "retrieval_queries",
        "acc@1",
        "acc@5",
        "acc@10",
        "mrr",
        "mono_total_pairs",
        "mono_used_pairs",
        "mono_skipped_pairs",
        "spearman_rho",
        "p_value",
        "retrieval_log",
        "monoling_log",
    ]

    with open(SUMMARY_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSummary saved to: {SUMMARY_CSV}")



# Pipeline steps


def run_preprocessing():
    """
    Запускает существующие preprocess-скрипты.
    Предполагается, что внутри preprocess_python.py и preprocess_java.py
    прописаны корректные input_path/output_path.
    """

    run_command(
        f"{PYTHON} src/preprocess_java.py",
        LOGS_DIR / "00_preprocess_java.log"
    )

    if not FULL_JAVA_CORPUS.exists():
        raise FileNotFoundError(
            f"After preprocessing, Java corpus was not found: {FULL_JAVA_CORPUS}"
        )


def train_baseline(percent: int, java_low_path: Path) -> Path:
    """
    Обучает обычную Java Word2Vec-модель без якорного метода.
    Alignment не выполняется.

    train_embeddings.py сам сохраняет:
    - models/java_w2v_{percent}
    - models/java_w2v_{percent}.vec
    """
    model_path = MODELS_DIR / f"java_w2v_{percent}"
    vec_path = MODELS_DIR / f"java_w2v_{percent}.vec"

    # Чтобы при повторном запуске модель не дообучалась поверх старой
    remove_if_exists(model_path)
    remove_if_exists(vec_path)

    train_log = LOGS_DIR / f"{percent}_baseline_train.log"

    run_command(
        f"{PYTHON} src/train_embeddings.py "
        f"{java_low_path} "
        f"{model_path} "
        f"w2v "
        f"1",
        train_log
    )

    if not vec_path.exists():
        raise FileNotFoundError(
            f"Expected vector file was not created: {vec_path}"
        )

    return vec_path


def train_anchored(percent: int, java_low_path: Path) -> tuple[Path, Path]:
    """
    Обучает anchored Java-модель через run_experiment.py.

    Возвращает:
    - Java-only anchored модель;
    - общий Python+Java anchored файл.
    """
    java_anchored_path = MODELS_DIR / f"java_anchored_{percent}.vec"
    python_java_anchored_path = MODELS_DIR / f"python_java_anchored_{percent}.vec"

    remove_if_exists(java_anchored_path)
    remove_if_exists(python_java_anchored_path)

    config_path = create_anchor_config(
        percent=percent,
        java_low_path=java_low_path,
        java_anchored_path=java_anchored_path,
        python_java_anchored_path=python_java_anchored_path,
    )

    log_path = LOGS_DIR / f"{percent}_anchored_train.log"

    run_command(
        f"{PYTHON} run_experiment.py {config_path}",
        log_path
    )

    if not java_anchored_path.exists():
        raise FileNotFoundError(
            f"Expected anchored Java vectors were not created: {java_anchored_path}"
        )

    return java_anchored_path, python_java_anchored_path


def run_retrieval(percent: int, model_type: str, java_model_path: Path) -> tuple[str, Path]:
    predictions_path = OUTPUTS_DIR / f"retrieval_{model_type}_{percent}.tsv"
    log_path = LOGS_DIR / f"{percent}_{model_type}_retrieval.log"

    output = run_command(
        f"{PYTHON} experiments/code_retrieval/my_evaluate_code_retrieval.py "
        f"--python-code {EVAL_PY_CODE} "
        f"--java-code {EVAL_JAVA_CODE} "
        f"--python-map {EVAL_PY_MAP} "
        f"--java-map {EVAL_JAVA_MAP} "
        f"--python-model {PYTHON_MODEL} "
        f"--java-model {java_model_path} "
        f"--predictions-out {predictions_path}",
        log_path
    )

    return output, log_path


def run_monoling(percent: int, model_type: str, java_model_path: Path) -> tuple[str, Path]:
    result_path = OUTPUTS_DIR / f"java_monolingual_{model_type}_{percent}.tsv"
    log_path = LOGS_DIR / f"{percent}_{model_type}_monoling.log"

    output = run_command(
        f"{PYTHON} experiments/monoling/evaluate_java_monolingual_similarity.py "
        f"--model {java_model_path} "
        f"--gold {MONOLING_GOLD} "
        f"--output {result_path}",
        log_path
    )

    return output, log_path



# Main experiment

def run_all():
    ensure_dirs()
    check_required_files()

    print("\nStarting preprocessing...")
    run_preprocessing()

    summary_rows = []

    for percent in SIZES:
        print("\n" + "#" * 90)
        print(f"STARTING EXPERIMENT FOR JAVA CORPUS SIZE: {percent}%")
        print("#" * 90 + "\n")

        java_low_path = CORPORA_DIR / f"java_low_{percent}.txt"

        create_low_resource_corpus(
            input_path=FULL_JAVA_CORPUS,
            output_path=java_low_path,
            percent=percent,
            seed=SEED,
        )

        
        # Baseline without alignment
        

        baseline_vec = train_baseline(percent, java_low_path)

        baseline_retrieval_output, baseline_retrieval_log = run_retrieval(
            percent=percent,
            model_type="baseline_no_alignment",
            java_model_path=baseline_vec,
        )

        baseline_monoling_output, baseline_monoling_log = run_monoling(
            percent=percent,
            model_type="baseline",
            java_model_path=baseline_vec,
        )

        baseline_retrieval_metrics = parse_retrieval_metrics(baseline_retrieval_output)
        baseline_monoling_metrics = parse_monoling_metrics(baseline_monoling_output)

        summary_rows.append({
            "percent": percent,
            "model_type": "baseline_no_alignment",
            "java_model": str(baseline_vec),
            "java_vocab_size": parse_vocab_size(baseline_monoling_output),
            "retrieval_queries": baseline_retrieval_metrics["queries"],
            "acc@1": baseline_retrieval_metrics["acc@1"],
            "acc@5": baseline_retrieval_metrics["acc@5"],
            "acc@10": baseline_retrieval_metrics["acc@10"],
            "mrr": baseline_retrieval_metrics["mrr"],
            "mono_total_pairs": baseline_monoling_metrics["mono_total_pairs"],
            "mono_used_pairs": baseline_monoling_metrics["mono_used_pairs"],
            "mono_skipped_pairs": baseline_monoling_metrics["mono_skipped_pairs"],
            "spearman_rho": baseline_monoling_metrics["spearman_rho"],
            "p_value": baseline_monoling_metrics["p_value"],
            "retrieval_log": str(baseline_retrieval_log),
            "monoling_log": str(baseline_monoling_log),
        })

        
        # Anchored model
        

        anchored_vec, bilingual_vec = train_anchored(percent, java_low_path)

        anchored_retrieval_output, anchored_retrieval_log = run_retrieval(
            percent=percent,
            model_type="anchored",
            java_model_path=anchored_vec,
        )

        anchored_monoling_output, anchored_monoling_log = run_monoling(
            percent=percent,
            model_type="anchored",
            java_model_path=anchored_vec,
        )

        anchored_retrieval_metrics = parse_retrieval_metrics(anchored_retrieval_output)
        anchored_monoling_metrics = parse_monoling_metrics(anchored_monoling_output)

        summary_rows.append({
            "percent": percent,
            "model_type": "anchored",
            "java_model": str(anchored_vec),
            "java_vocab_size": parse_vocab_size(anchored_monoling_output),
            "retrieval_queries": anchored_retrieval_metrics["queries"],
            "acc@1": anchored_retrieval_metrics["acc@1"],
            "acc@5": anchored_retrieval_metrics["acc@5"],
            "acc@10": anchored_retrieval_metrics["acc@10"],
            "mrr": anchored_retrieval_metrics["mrr"],
            "mono_total_pairs": anchored_monoling_metrics["mono_total_pairs"],
            "mono_used_pairs": anchored_monoling_metrics["mono_used_pairs"],
            "mono_skipped_pairs": anchored_monoling_metrics["mono_skipped_pairs"],
            "spearman_rho": anchored_monoling_metrics["spearman_rho"],
            "p_value": anchored_monoling_metrics["p_value"],
            "retrieval_log": str(anchored_retrieval_log),
            "monoling_log": str(anchored_monoling_log),
        })

        # Сохраняем summary после каждого размера корпуса,
        # чтобы не потерять уже полученные результаты при ошибке на следующем шаге.
        write_summary(summary_rows)

    print("\nAll experiments completed.")
    print(f"Final summary: {SUMMARY_CSV}")
    print(f"Logs directory: {LOGS_DIR}")


if __name__ == "__main__":
    run_all()