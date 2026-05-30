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


# ===== кластеризация =====
k = 19 # можно менять (10–50 разумно)
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(vectors)


# ===== группируем слова =====
cluster_words = defaultdict(list)

for word, c in zip(words, clusters):
    cluster_words[c].append(word)


#===== вывод кластеров =====
print("\n=== CLUSTERS ===")
# with open("outputs/clusters.txt", "w") as f:
#     for c in range(k):
#         f.write(f"Cluster {c}:\n\n")
#         for word in cluster_words[c]:
#             f.write("{}\n".format(word))
for c in range(k):
    print(f"\nCluster {c}:")
    print(cluster_words[c])
    print(len(cluster_words[c]))


# ===== визуализация (PCA) =====
pca = PCA(n_components=2)
vec_2d = pca.fit_transform(vectors)


plt.figure(figsize=(10, 10))

plt.scatter(vec_2d[:, 0], vec_2d[:, 1],
            c=clusters, cmap="tab20",
            s=5, alpha=0.6)

plt.title("Java embeddings clustering baseline 2 (KMeans)")
plt.show()
