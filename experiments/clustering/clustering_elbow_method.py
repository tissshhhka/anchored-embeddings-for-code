from gensim.models import KeyedVectors
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict


# ===== загрузка =====
model = KeyedVectors.load_word2vec_format("models/java_anchored_10.vec")

words = model.index_to_key
vectors = model.vectors

print("Vocab size:", len(words))


print("Computing inertia for different k...")

inertia = []
k_values = range(1, 30 + 1)

for k in k_values:
    print(f"Fitting KMeans with k={k}")

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(vectors)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertia, marker="o")

plt.title("Метод локтя для определения числа кластеров")
plt.xlabel("Число кластеров (k)")
plt.ylabel("Сумма внутрикластерных расстояний")

plt.grid(True)
plt.show()