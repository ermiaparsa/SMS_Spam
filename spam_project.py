"""Train/evaluate an SMS spam filter and explain its predictions with greedy search."""
from __future__ import annotations

import argparse
import heapq
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # الرسم بدون نیاز به پنجرهٔ گرافیکی
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "SMSSpamCollection"
CLASSES = ("ham", "spam")
LABEL_FA = {"ham": "غیر اسپم", "spam": "اسپم"}
SEED = 42
TOKEN_RE = re.compile(r"[a-z]{2,}")
STOP_WORDS = ENGLISH_STOP_WORDS - {"no", "not", "never", "nor", "neither", "without"}


def clean_text(text: str) -> str:
    """Lowercase, keep English letter tokens, then remove stop words."""
    words = TOKEN_RE.findall(text.lower())
    return " ".join(word for word in words if word not in STOP_WORDS)


def load_data(path: Path) -> tuple[pd.DataFrame, dict]:
    # فایل UCI بدون سرستون است. تنها نخستین Tab جداکنندهٔ برچسب و متن است.
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            label, sep, raw_text = line.partition("\t")
            if not sep or label not in CLASSES:
                raise ValueError(f"Invalid data row {line_no} in {path}")
            rows.append((line_no, raw_text, label))
    df = pd.DataFrame(rows, columns=["source_line", "raw_text", "label"])
    df["text"] = df["raw_text"].map(clean_text)
    original_counts = count_labels(df)
    empty = df["text"].eq("")
    nonempty = df.loc[~empty]
    # اگر دو متن پس از پاک‌سازی یکسان اما برچسب‌هایشان متضاد باشند، هیچ‌یک را نگه نمی‌داریم.
    conflicts = nonempty.groupby("text")["label"].transform("nunique").gt(1)
    consistent = nonempty.loc[~conflicts]
    cleaned = consistent.drop_duplicates(subset="text").reset_index(drop=True)
    stats = {
        "raw_rows": len(df),
        "raw_label_counts": original_counts,
        "empty_removed": int(empty.sum()),
        "conflicting_rows_removed": int(conflicts.sum()),
        "duplicate_rows_removed": len(consistent) - len(cleaned),
        "clean_rows": len(cleaned),
        "clean_label_counts": count_labels(cleaned),
    }
    return cleaned, stats


def count_labels(frame: pd.DataFrame) -> dict[str, int]:
    return {label: int(frame["label"].eq(label).sum()) for label in CLASSES}


def split_data(cleaned: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(cleaned, test_size=0.30, random_state=SEED, stratify=cleaned["label"])


@dataclass(frozen=True)
class Keyword:
    word: str
    count: int
    llr: float
    weight: float


@dataclass(frozen=True)
class Explanation:
    label: str
    clean_text: str
    prior_log_odds: float
    log_odds: float
    other_weight: float
    keywords: list[Keyword]
    known_terms: int


def greedy_keywords(candidates: list[Keyword], top_k: int) -> list[Keyword]:
    """Start with nothing selected; greedily add the largest remaining |weight|.

    Independent weights and a fixed size make this greedy rule optimal for
    maximizing the sum of absolute contributions. Break ties alphabetically.
    """
    if top_k < 0:
        raise ValueError("top_k must be nonnegative")
    # Min-heap with a negative key behaves like a max-heap on absolute weight.
    heap = [(-abs(term.weight), term.word, i) for i, term in enumerate(candidates) if term.weight != 0]
    heapq.heapify(heap)
    selected = []
    for _ in range(min(top_k, len(heap))):
        _, _, i = heapq.heappop(heap)
        selected.append(candidates[i])
    return selected


class SpamFilter:
    def __init__(self, train: pd.DataFrame) -> None:
        # واژگان و تمام پارامترهای مدل فقط از بخش آموزش ساخته می‌شوند.
        self.vectorizer = CountVectorizer(lowercase=False, tokenizer=str.split, token_pattern=None)
        x_train = self.vectorizer.fit_transform(train["text"])
        self.model = MultinomialNB(alpha=1.0).fit(x_train, train["label"])
        self.words = self.vectorizer.get_feature_names_out()
        self.ham_idx = int(np.flatnonzero(self.model.classes_ == "ham")[0])
        self.spam_idx = int(np.flatnonzero(self.model.classes_ == "spam")[0])
        self.llr = self.model.feature_log_prob_[self.spam_idx] - self.model.feature_log_prob_[self.ham_idx]
        self.prior = float(self.model.class_log_prior_[self.spam_idx] - self.model.class_log_prior_[self.ham_idx])

    def predict_clean(self, texts: pd.Series) -> np.ndarray:
        return self.model.predict(self.vectorizer.transform(texts))

    def explain(self, text: str, top_k: int = 3) -> Explanation:
        cleaned = clean_text(text)
        x = self.vectorizer.transform([cleaned])
        label = str(self.model.predict(x)[0])
        # هر مؤلفه اختلاف دو log-posterior است؛ ثابت نرمال‌سازی در تفاضل حذف می‌شود.
        logp = self.model.predict_log_proba(x)[0]
        log_odds = float(logp[self.spam_idx] - logp[self.ham_idx])
        candidates = [
            Keyword(str(self.words[i]), int(n), float(self.llr[i]), float(n * self.llr[i]))
            for i, n in zip(x.indices, x.data)
        ]
        keywords = greedy_keywords(candidates, top_k)
        selected_words = {term.word for term in keywords}
        other_weight = sum((term.weight for term in candidates if term.word not in selected_words), 0.0)
        return Explanation(label, cleaned, self.prior, log_odds, other_weight, keywords, len(candidates))


def demo(model: SpamFilter, text: str, top_k: int = 3) -> Explanation:
    """Print the Persian label and the most influential words for an input message."""
    explanation = model.explain(text, top_k)
    print(f"نتیجه: {LABEL_FA[explanation.label]} ({explanation.label})")
    print(f"امتیاز نهایی (log-odds): {explanation.log_odds:+.3f}")
    if not explanation.known_terms:
        print("هیچ واژه‌ای در واژگان مدل نبود؛ تصمیم فقط بر اساس احتمال پیشین گرفته شد.")
    elif not explanation.keywords:
        print("واژه‌ای برای نمایش انتخاب نشد.")
    else:
        print("کلمات مؤثر (وزن مثبت به نفع اسپم و منفی به نفع غیر اسپم):")
        for term in explanation.keywords:
            print(f"  {term.word}: {term.weight:+.3f} ({term.count}x)")
    return explanation


def evaluate(model: SpamFilter, test: pd.DataFrame, predictions: np.ndarray, out: Path) -> dict:
    matrix = confusion_matrix(test["label"], predictions, labels=CLASSES)
    precision, recall, f1, support = precision_recall_fscore_support(
        test["label"], predictions, labels=CLASSES, zero_division=0
    )
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.6), layout="constrained")
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix · held-out test set", pad=12)
    fig.savefig(out / "confusion_matrix.png", dpi=180, facecolor="white")
    plt.close(fig)
    return {
        "label_order": list(CLASSES),
        "confusion_matrix": matrix.tolist(),
        "accuracy": float(np.mean(predictions == test["label"].to_numpy())),
        "majority_baseline_accuracy": float(test["label"].eq("ham").mean()),
        "macro_f1": float(f1.mean()),
        "by_label": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(CLASSES)
        },
        "vocabulary_size": len(model.words),
    }


def draw_decision_graph(explanation: Explanation, out: Path) -> None:
    # یال‌های پیوسته مسیر انتخاب حریصانه تا تصمیم واقعی را نشان می‌دهند.
    exp = explanation
    stages = [("message\nprior", f"{exp.prior_log_odds:+.2f}", "#e7edf6", "#223a60")]
    running = exp.prior_log_odds
    for term in exp.keywords:
        running += term.weight
        fill, ink = ("#fce9ee", "#971c41") if term.weight > 0 else ("#dcf4eb", "#075c47")
        stages.append((f"{term.word}\n{term.weight:+.2f}", f"sum {running:+.2f}", fill, ink))
    stages.append((f"other words\n{exp.other_weight:+.2f}", f"sum {exp.log_odds:+.2f}", "#e7edf6", "#223a60"))
    graph = nx.DiGraph()
    for i in range(len(stages) - 1):
        graph.add_edge(i, i + 1)
    graph.add_edges_from((len(stages) - 1, label) for label in CLASSES)
    end_x = len(stages) + 0.20
    pos = {i: (i, 0) for i in range(len(stages))}
    pos.update({"spam": (end_x, 0.44), "ham": (end_x, -0.44)})
    other_label = "ham" if exp.label == "spam" else "spam"
    dropped = (len(stages) - 1, other_label)

    fig, ax = plt.subplots(figsize=(10.3, 1.65), dpi=180)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.955, bottom=0.08)
    ax.set(xlim=(-0.52, end_x + 0.50), ylim=(-0.78, 0.81))
    ax.axis("off")
    node_text = {}
    for i, (label, total, fill, ink) in enumerate(stages):
        node_text[i] = ax.text(i, 0, label, ha="center", va="center", fontsize=12, weight="bold", color=ink,
                               bbox=dict(boxstyle="round,pad=0.36", fc=fill, ec=ink, lw=0.85))
        ax.text(i, -0.42, total, ha="center", va="center", fontsize=10, color="#394b64")
    for label in CLASSES:
        active = exp.label == label
        ink = ("#971c41" if label == "spam" else "#075c47") if active else "#596579"
        fill = ("#fce9ee" if label == "spam" else "#dcf4eb") if active else "#f4f6f9"
        node_text[label] = ax.text(*pos[label], label.upper(), ha="center", va="center", fontsize=12, color=ink,
                                   weight="bold" if active else "normal",
                                   bbox=dict(boxstyle="round,pad=0.38", fc=fill, ec=ink))
    # اندازهٔ واقعی کادرها را به دست آور تا سر پیکان زیر متن پنهان نشود.
    fig.canvas.draw()
    for start, end in graph.edges:
        dashed = (start, end) == dropped
        ax.add_patch(FancyArrowPatch(
            pos[start], pos[end], patchA=node_text[start].get_bbox_patch(),
            patchB=node_text[end].get_bbox_patch(), shrinkA=2, shrinkB=2, arrowstyle="-|>",
            mutation_scale=13, linewidth=1.2, linestyle="--" if dashed else "-",
            color="#a3afc2" if dashed else "#536784", zorder=1,
        ))
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


def make_examples(model: SpamFilter, test: pd.DataFrame, predictions: np.ndarray, out: Path) -> list[dict]:
    cases = [("spam", "spam"), ("ham", "ham"), ("ham", "spam"), ("spam", "ham"), ("spam", "spam")]
    items = list(test.assign(predicted=predictions).sort_values("source_line").itertuples(index=False))
    used = set()
    examples = []
    for i, (actual, predicted) in enumerate(cases, 1):
        # به ترتیب فایل منبع: اولین نمونهٔ مناسب، بدون تکرار و با سه واژهٔ قابل نمایش.
        for row in items:
            if row.source_line in used or (row.label, row.predicted) != (actual, predicted):
                continue
            exp = model.explain(row.raw_text)
            if len(exp.keywords) == 3:
                break
        else:
            # برای دادهٔ جایگزین که همهٔ انواع نتیجه را ندارد، یک پیام دیگر انتخاب می‌کنیم.
            row = next((item for item in items if item.source_line not in used), None)
            if row is None:
                break
            exp = model.explain(row.raw_text)
            actual = row.label
        used.add(row.source_line)
        filename = f"decision_{i:02d}.png"
        draw_decision_graph(exp, out / filename)
        examples.append({"source_line": row.source_line, "actual": actual, "raw_text": row.raw_text,
                         "graph": filename, **asdict(exp)})
    return examples


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="UCI TSV file (label, raw text)")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="evaluation output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--message", help="classify a single raw message")
    mode.add_argument("--interactive", action="store_true", help="repeatedly classify user messages")
    parser.add_argument("--top-k", type=int, default=3, help="maximum number of demo keywords (default: 3)")
    args = parser.parse_args()
    if args.top_k < 0:
        parser.error("--top-k must be nonnegative")
    if not args.data.is_file():
        parser.error(f"dataset not found: {args.data} (see README.md)")
    cleaned, data_stats = load_data(args.data)
    train, test = split_data(cleaned)
    model = SpamFilter(train)
    if args.message is not None:
        demo(model, args.message, args.top_k)
    elif args.interactive:
        print("متن انگلیسی پیام را وارد کنید. برای خروج :q را وارد کنید.")
        while True:
            try:
                text = input("SMS> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if text.strip() == ":q":
                break
            demo(model, text, args.top_k)
    else:
        predictions = model.predict_clean(test["text"])
        metrics = evaluate(model, test, predictions, args.out)
        metrics.update({"data": data_stats, "split": {
            "seed": SEED, "test_size": 0.30, "train_rows": len(train), "test_rows": len(test),
            "train_label_counts": count_labels(train), "test_label_counts": count_labels(test),
        }})
        cleaned[["text", "label"]].to_csv(args.out / "cleaned.csv", index=False)
        examples = make_examples(model, test, predictions, args.out)
        save_json(args.out / "examples.json", examples)
        save_json(args.out / "evaluation.json", metrics)
        print(f"Accuracy: {metrics['accuracy']:.4f} | Spam F1: {metrics['by_label']['spam']['f1']:.4f}")
        print(f"Confusion matrix (true rows, predicted columns; ham, spam): {metrics['confusion_matrix']}")
        print(f"Saved evaluation and {len(examples)} decision graphs to {args.out.resolve()}")


if __name__ == "__main__":
    main()
