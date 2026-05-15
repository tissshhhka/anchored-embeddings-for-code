from gensim.models import Word2Vec
from gensim.models.fasttext import FastText
import multiprocessing
from utils import SentenceIterator, EpochSaver, EpochLogger
import sys
from os.path import exists


"""
Training monolingual embeddings (Word2Vec / FastText)

Usage:
python src/train_embeddings.py \
    data/corpora/python_corpus.txt \
    models/python_w2v \
    w2v \
    1
"""


# ========================
# Arguments
# ========================

src_data_path = sys.argv[1]
model_path = sys.argv[2]
model_type = sys.argv[3] if len(sys.argv) > 3 else "w2v"
preprocessed = int(sys.argv[4]) if len(sys.argv) > 4 else 1


# ========================
# Load data
# ========================

print(f"Loading corpus from {src_data_path}...")
sentences = SentenceIterator(src_data_path, preprocessed)


# ========================
# Model selection
# ========================

if model_type == "w2v":
    ModelClass = Word2Vec
elif model_type == "ftt":
    ModelClass = FastText
else:
    raise ValueError("model_type must be 'w2v' or 'ftt'")


# ========================
# Training or continue training
# ========================

if exists(model_path):
    print(f"Loading existing model: {model_path}")
    model = ModelClass.load(model_path)

    print("Continuing training...")
    model.train(
        corpus_iterable=sentences,
        total_examples=model.corpus_count,
        epochs=model.epochs,
        callbacks=[EpochSaver(model_path), EpochLogger()],
        report_delay=1
    )

else:
    print("Initializing new model...")

    model = ModelClass(
        sg=1,  # skip-gram (лучше для кода)
        vector_size=300,
        window=5,
        min_count=2,  # важно для редких токенов в коде
        workers=multiprocessing.cpu_count(),
        epochs=10
    )

    print("Building vocabulary...")
    model.build_vocab(corpus_iterable=sentences)

    print("Training model...")
    model.train(
        corpus_iterable=sentences,
        total_examples=model.corpus_count,
        epochs=model.epochs,
        callbacks=[EpochSaver(model_path), EpochLogger()]
    )


# ========================
# Save model
# ========================

print("Saving model...")
model.save(model_path)

# важно для anchor_embedding_training.py
vec_path = model_path + ".vec"
print(f"Saving vectors in word2vec format: {vec_path}")
model.wv.save_word2vec_format(vec_path)

print("Done.")