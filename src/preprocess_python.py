import re


# ключевые слова Python
PY_KEYWORDS = {
    'False','None','True','and','as','assert','async','await','break',
    'class','continue','def','del','elif','else','except','finally',
    'for','from','global','if','import','in','is','lambda','nonlocal',
    'not','or','pass','raise','return','try','while','with','yield'
}

# важные встроенные функции
BUILTINS = {
    'print','len','range','max','min','sum','round','abs','pow'
}

# служебные токены XLCoST
SPECIAL_TOKENS = {"NEW_LINE", "INDENT", "DEDENT"}


def normalize_token(token):
    """
    Нормализация токена:
    - убираем шум
    - приводим к компактному словарю
    """

    # удалить служебные токены
    if token in SPECIAL_TOKENS:
        return None

    # строки
    if token.startswith('"') or token.startswith("'"):
        return "STR"

    # числа
    if re.fullmatch(r"\d+", token):
        return "NUM"

    # ключевые слова и builtins
    if token in PY_KEYWORDS or token in BUILTINS:
        return token

    # операторы и пунктуация
    if re.fullmatch(r"[+\-*/%=<>!&|^~.,:;()\[\]{}]", token):
        return token

    # идентификаторы
    if re.fullmatch(r"[A-Za-z_]\w*", token):
        return "VAR"

    return token


def split_into_functions(tokens):
    """
    Делим поток токенов на функции по 'def'
    """
    functions = []
    current = []

    for token in tokens:
        if token == "def":
            if current:
                functions.append(current)
            current = ["def"]
        else:
            current.append(token)

    if current:
        functions.append(current)

    return functions


def process_file(input_path, output_path):
    """
    Основной pipeline
    """

    print("Reading file...")
    with open(input_path, 'r', encoding='utf-8') as f:
        tokens = f.read().split()

    print(f"Total tokens: {len(tokens)}")

    tokens = [t for t in tokens if t not in {"NEW_LINE", "INDENT", "DEDENT"}]

    print("Splitting into functions...")
    functions = split_into_functions(tokens)

    print(f"Total functions: {len(functions)}")

    print("Writing output...")
    with open(output_path, 'w', encoding='utf-8') as out:
        for func in functions:
            if len(func) > 5:  # фильтр коротких
                out.write(" ".join(func) + "\n")

    print("Done.")


if __name__ == "__main__":
    process_file(
        input_path="../data/corpora/Python_corpus.py",
        output_path="../data/corpora/python_corpus.txt"
    )