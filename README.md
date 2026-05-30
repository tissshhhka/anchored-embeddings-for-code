## Описание эксперимента

В работе исследуется применение якорного метода для построения векторных представлений токенов языка Java в малоресурсном сценарии. В качестве высокоресурсного языка используется Python, в качестве целевого малоресурсного языка — Java. Данные взяты из набора XLCoST, содержащего параллельные решения задач на разных языках программирования.

Основная идея эксперимента состоит в сравнении двух вариантов Java-векторных представлений:

1. **Базовая Java-модель без выравнивания** — Word2Vec-модель, обученная только на малом Java-корпусе. Она используется как контрольный вариант: в задаче Python→Java retrieval такая модель не должна показывать высокое качество, поскольку Python- и Java-векторы обучены независимо и находятся в разных векторных пространствах.
2. **Anchored Java-модель** — Java-модель, обученная с использованием якорного метода. Часть Java-токенов инициализируется соответствующими Python-векторами из заранее обученной Python-модели, после чего обучение проводится на малом Java-корпусе.

Python-модель `models/python_w2v.vec` используется как заранее обученное опорное пространство и в управляющем эксперименте заново не обучается.

## Данные

Основные данные проекта расположены в папке `data/`.

```text
data/
├── anchors.txt                         # якорный словарь Python–Java
├── corpora/
│   ├── Java_corpus.java                 # исходный Java-корпус
│   ├── java_corpus.txt                  # очищенный Java-корпус
│   ├── java_low_10.txt                  # 10% Java-корпуса
│   ├── java_low_20.txt                  # 20% Java-корпуса
│   ├── java_low_30.txt                  # 30% Java-корпуса
│   ├── java_low_40.txt                  # 40% Java-корпуса
│   └── java_low_50.txt                  # 50% Java-корпуса
├── eval_biling/
│   ├── val-Java-Python-tok.py           # Python-код для retrieval-оценки
│   ├── val-Java-Python-tok.java         # Java-код для retrieval-оценки
│   ├── val-Python-map.jsonl             # разметка строк Python по problem_id
│   └── val-Java-map.jsonl               # разметка строк Java по problem_id
└── eval_monoling/
    └── java_similarity_gold.csv         # ручная разметка сходства Java-токенов
```

Для моделирования малоресурсного сценария из очищенного Java-корпуса создаются выборки объёмом 10%, 20%, 30%, 40% и 50% от исходного корпуса.

## Запуск полного эксперимента

Полный эксперимент запускается управляющим скриптом:

```bash
python run_corpus_size_experiments.py
```

Скрипт выполняет следующие шаги:

1. запускает предобработку Java-корпуса;
2. создаёт малоресурсные Java-корпусы объёмом 10%, 20%, 30%, 40% и 50%;
3. для каждого объёма обучает базовую Java Word2Vec-модель;
4. для каждого объёма обучает anchored Java-модель;
5. проводит Python→Java code-to-code retrieval;
6. проводит моноязычную оценку Java-векторов;
7. сохраняет полные логи и итоговую таблицу результатов.

Python-модель при этом не переобучается: она используется как фиксированное опорное пространство.

## Code-to-code retrieval

В задаче code-to-code retrieval проверяется, насколько хорошо модель сопоставляет параллельные Python- и Java-сниппеты из валидационной выборки XLCoST.

Код разделяется на сниппеты по map-файлам:

```text
val-Python-map.jsonl
val-Java-map.jsonl
```

Каждый сниппет представляется как среднее значение векторов его токенов:

```text
snippet_vector = mean(token_vectors)
```

Токены, отсутствующие в словаре модели, пропускаются. После усреднения векторы сниппетов нормализуются, затем для каждого Python-сниппета ищутся ближайшие Java-сниппеты по cosine similarity.

Оцениваются следующие метрики:

* `Acc@1` — правильный Java-сниппет находится на первом месте;
* `Acc@5` — правильный Java-сниппет входит в топ-5;
* `Acc@10` — правильный Java-сниппет входит в топ-10;
* `MRR` — средний обратный ранг правильного ответа.

## Monolingual similarity

Моноязычный эксперимент оценивает качество Java-векторов внутри одного языка. Для этого используется файл:

```text
data/eval_monoling/java_similarity_gold.csv
```

В нём заданы пары Java-токенов и ручная оценка их сходства по шкале:

```text
0 — токены не связаны
1 — частично или контекстно связаны
2 — близкие или функционально похожие токены
```

Для каждой пары считается cosine similarity между векторами токенов. Затем вычисляется корреляция Спирмена между ручными оценками и значениями cosine similarity.

Основная метрика:

```text
Spearman rho
```

Чем выше значение `rho`, тем лучше порядок близости токенов в модели соответствует ручной разметке.

## Выходные файлы

Результаты полного эксперимента сохраняются в папку:

```text
outputs/corpus_size_experiments/
```

Основной итоговый файл:

```text
outputs/corpus_size_experiments/summary.csv
```

В нём собраны результаты по всем объёмам корпуса и двум типам моделей: базовой Java-модели без выравнивания и anchored Java-модели.

Полные логи запусков сохраняются в:

```text
outputs/corpus_size_experiments/logs/
```

Примеры логов:

```text
10_baseline_no_alignment_retrieval.log
10_anchored_retrieval.log
10_baseline_monoling.log
10_anchored_monoling.log
```

Подробные результаты retrieval сохраняются в TSV-файлы, например:

```text
retrieval_baseline_no_alignment_10.tsv
retrieval_anchored_10.tsv
```

Результаты моноязычного эксперимента сохраняются в файлы вида:

```text
java_monolingual_baseline_10.tsv
java_monolingual_anchored_10.tsv
```

## Опорные статьи
[1] Viktor Hangya, Silvia Severini, Radoslav Ralev, Alexander Fraser and Hinrich Schütze. 2023. [Multilingual Word Embeddings for Low-Resource Languages using Anchors and a Chain of Related Languages](https://aclanthology.org/2023.mrl-1.8/). In Proceedings of the The 3nd Workshop on Multi-lingual Representation Learning (MRL)

[2] Tobias Eder, Viktor Hangya, and Alexander Fraser. 2021. [Anchor-based Bilingual Word Embeddings for Low-Resource Languages](https://aclanthology.org/2021.acl-short.30). In Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 2: Short Papers)

[3] Leah Michel, Viktor Hangya, and Alexander Fraser. 2020. [Exploring Bilingual Word Embeddings for Hiligaynon](https://aclanthology.org/2020.lrec-1.313.pdf), a Low-Resource Language. In Proceedings of The 12th Language Resources and Evaluation Conference
