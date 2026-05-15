def create_low_resource(input_path, output_path, fraction=0.1):
    with open(input_path, "r", encoding="utf-8") as f:
        lines = []
        for line in f:
            line = line.strip()
            lines.append(line)

        sampled = lines[:int(len(lines) * fraction)]

    print("Writing output...")
    with open(output_path, "w", encoding="utf-8") as out:
        for func in sampled:
            out.write(func + "\n")

    print("Done.")


if __name__ == "__main__":
    create_low_resource(
        input_path="../data/corpora/java_corpus.txt",
        output_path="../data/corpora/java_low_10.txt",
        fraction=0.1
    )