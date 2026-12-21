"""Reconstruct the exact user prompts and selected teacher responses from public GSM8K-RU."""

import ast
import csv
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
from string import ascii_uppercase

INSTRUCTION = """Запишите формулу решения задачи, верную при изменении исходных величин. Числа в квадратных скобках заменяйте соответствующими латинскими буквами. Другие константы, например 100 при расчёте процентов, разрешены.
Синтаксис Python, только буквы, целые числа, + - * / и скобки. Выведите одно выражение без слов, без знака равенства и без вычисления ответа.
Примеры
В [A=7] коробках по [B=4] яблока, съели [C=6]. Осталось? → A*B-C
Цена [A=80] рублей, скидка [B=15] процентов. Новая цена? → A*(1-B/100)

Задача
"""
OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def parse_formula(text, dimensions):
    def tokens(node):
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return tokens(node.left) + tokens(node.right) + [OPS[type(node.op)]]
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 10**9:
            return [str(node.value)]
        if isinstance(node, ast.Name) and len(node.id) == 1 and node.id in ascii_uppercase[:dimensions]:
            return [node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
            return (
                ["0", *tokens(node.operand), "-"]
                if isinstance(node.op, ast.USub)
                else tokens(node.operand)
            )
        raise ValueError("unsupported expression")

    if not text:
        return ""
    text = text.strip().replace("−", "-").replace("×", "*").replace("÷", "/")
    fence = chr(96) * 3
    if text.startswith(fence) and text.endswith(fence):
        text = text[3:-3].removeprefix("python").strip()
    text = text.strip(chr(96)).strip()
    if (
        not text
        or len(text) > 1024
        or any(t not in ascii_uppercase + "0123456789 +-*/()\r\n\t" for t in text)
    ):
        return ""
    try:
        seq = tokens(ast.parse(text, mode="eval").body)
        return " ".join(seq) if len(seq) <= 128 else ""
    except (ValueError, SyntaxError, RecursionError):
        return ""


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def dump(data):
    return (json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n").encode()


HERE = Path(__file__).resolve().parent
REVISION = "5b475005f3eb4efe9fbdf1881de2ff28ad14d63b"
FILES = {
    "train": (
        "train-00000-of-00001-c804e3b8a8d077d5.parquet",
        "69cfd4fccc003aa8532d4ff884b7813f9249ce47c5da4366e97d90d9c4aa56e2",
    ),
    "test": (
        "test-00000-of-00001-4682b6bbce9d8adc.parquet",
        "b15eee57f064f28273dbdf23467c358c0549bbbd7fde292298d906d3c221eac0",
    ),
}
EXPECTED = {
    "proof": "b750e4f014abd6f0a99fd0fcd4bc0f35f0e9a784f5d197a01b87ec7315150307",
    "point": "122a7ddd1a056164b4c75e6e6642a5994c138559c6a75ed933d7096cbe96b621",
    "test": "9d19af40650e854c72c85d120fe76454b11292e1a86c4abf571e31cdd9e5a7b7",
}
if not __debug__:
    raise RuntimeError("Run without -O to keep data and training checks enabled.")


def column(split, data_dir, field="question"):
    import pyarrow.parquet as pq

    name, expected = FILES[split]
    if data_dir is None:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download("d0rj/gsm8k-ru", f"data/{name}", repo_type="dataset", revision=REVISION)
        )
    else:
        path = data_dir / name
    assert sha(path.read_bytes()) == expected, f"Unexpected {name}"
    return pq.read_table(path, columns=[field])[field].to_pylist()


def message(text):
    # This compact expression matches all stored number spans on these fixed subsets.
    letters = iter(ascii_uppercase)
    values = []

    def mark(match):
        value = Fraction(match[0].replace(" ", "").replace(",", "."))
        values.append(value)
        return f"[{next(letters)}={value}]"

    task = re.sub(r"[+-]?\d+(?: \d{3})*(?:[.,]\d+)?", mark, text)
    return {"role": "user", "content": INSTRUCTION + task}, values


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def targets():
    labels = {a: {} for a in ("proof", "point")}
    for row in read_csv(HERE / "targets.csv"):
        if row["point"] == "same":
            row["point"] = row["proof"]
        for arm, subset in labels.items():
            if row[arm]:
                subset[int(row["row"])] = (int(row["index"]), row[arm])
    expected = {
        (r["source"], int(r["row"])): r["rpn"]
        for r in read_csv(HERE.parent / "data" / "expressions.csv")
        if r["source"] in labels
    }
    assert {
        (arm, i): parse_formula(raw, 26)
        for arm, subset in labels.items()
        for i, (_, raw) in subset.items()
    } == expected
    assert len(labels["proof"]) == len(labels["point"]) == 1128
    assert len(set(labels["proof"]) & set(labels["point"])) == 970
    return labels


def load_data(data_dir=None):
    text = column("train", data_dir)
    train = {}
    for arm, subset in targets().items():
        rows = []
        for index, raw in subset.values():
            user, values = message(text[index])
            assert parse_formula(raw, len(values))
            rows.append(
                {
                    "id": f"gsm8k-ru-train-{index:04d}",
                    "messages": [user, {"role": "assistant", "content": raw}],
                }
            )
        if arm == "point":
            rows.sort(key=lambda q: sha(("point-subset-v1|" + q["id"]).encode()))
        assert sha(b"".join(map(dump, rows))) == EXPECTED[arm], arm
        train[arm] = rows
    text = column("test", data_dir)
    queries = []
    for row in read_csv(HERE / "queries.csv"):
        q = {k: int(v) for k, v in row.items()}
        user, values = message(text[q["index"]])
        queries.append(dict(**q, dim=len(values), values=values, messages=[user]))
    assert [q["row"] for q in queries] == list(range(438, 939))
    assert sha(b"".join(dump(q["messages"]) for q in queries)) == EXPECTED["test"]
    return train, queries


def answer_key(queries, data_dir=None):
    """Read only after generation. Match all 501 inputs and answers in the original evaluation."""
    answers = column("test", data_dir, "answer")
    keys = {}
    for q in queries:
        _, sep, tail = answers[q["index"]].rpartition("####")
        assert sep
        keys[q["row"]] = (" ".join(map(str, q["values"])), str(Fraction(tail.strip().replace(" ", ""))))
    assert sha(dump(keys)) == "eeb3ee6599fad772e5afd9f36704a5b887a32f46ede4e59bffd2cea2a8873e36"
    return keys
