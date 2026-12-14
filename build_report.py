"""Render the editable Persian report template to PDF from saved evaluation results."""
from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from string import Template

from weasyprint import HTML

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FA_DIGITS = str.maketrans("0123456789,.", "۰۱۲۳۴۵۶۷۸۹٬٫")
LABEL_FA = {"ham": "غیر اسپم", "spam": "اسپم"}
CASE_FA = {
    ("spam", "spam"): "تشخیص درست اسپم",
    ("ham", "ham"): "تشخیص درست غیر اسپم",
    ("ham", "spam"): "مثبت کاذب",
    ("spam", "ham"): "منفی کاذب",
}
NOTES = {
    (9, "spam", "spam"): "دو بار تکرار <bdi>claim</bdi> بیشترین سهم را دارد؛ وزن آن تقریباً دو برابر نسبت درست‌نمایی لگاریتمی تک‌تکرار است.",
    (5, "ham", "ham"): "هر سه واژهٔ منتخب امتیاز را پایین می‌آورند. <bdi>don</bdi> از قطعه‌قطعه شدن <bdi>don't</bdi> در پیش‌پردازش به دست آمده است.",
    (1083, "ham", "spam"): "هر سه واژه به نفع اسپم امتیاز داده‌اند، با اینکه متن یک سؤال عادی است. هیچ واژهٔ شناخته‌شدهٔ دیگری برای اصلاح امتیاز وجود ندارد.",
    (6, "spam", "ham"): "امتیاز پس از سه واژه مثبت است، اما مجموع واژه‌های دیگر آن را منفی می‌کند. این نمونه نشان می‌دهد که سه واژهٔ منتخب لزوماً برای بازسازی برچسب کافی نیستند.",
    (16, "spam", "spam"): "تکرار <bdi>wap</bdi> وزن آن را بالا برده است؛ <bdi>http</bdi> نیز در این پیام به نفع اسپم عمل می‌کند. این‌ها هم‌بستگی‌های داده‌اند، نه قواعد قطعی.",
}


def fa(value: int) -> str:
    return f"{value:,}".translate(FA_DIGITS)


def pct(value: float) -> str:
    return f'<bdi dir="ltr">{value * 100:.2f}%</bdi>'.translate(FA_DIGITS)


def graph_card(example: dict, index: int) -> str:
    actual, predicted = example["actual"], example["label"]
    line = example["source_line"]
    quote = example["raw_text"]
    if len(quote) > 99:
        quote = quote[:97].rsplit(" ", 1)[0] + " …"
    graphic = f"results/{Path(example['graph']).name}"
    note = NOTES.get((line, actual, predicted), "جهت و اندازهٔ وزن هر واژه در مسیر نمایش داده شده است.")
    return f'''<figure class="graph-card">
      <figcaption><strong>نمونهٔ {fa(index)} | {CASE_FA[actual, predicted]}</strong>
        <span>واقعی: {LABEL_FA[actual]} · پیش‌بینی: {LABEL_FA[predicted]} · سطر {fa(line)} منبع</span></figcaption>
      <blockquote dir="ltr">{escape(quote)}</blockquote>
      <img src="{escape(graphic, quote=True)}" alt="Decision graph {index}">
      <p>{note}</p>
    </figure>'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="......................................")
    parser.add_argument("--student-id", default="..............................")
    parser.add_argument("--output", type=Path, default=ROOT / "report.pdf")
    args = parser.parse_args()
    metrics = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    examples = json.loads((RESULTS / "examples.json").read_text(encoding="utf-8"))
    if len(examples) != 5:
        parser.error("the report expects five graphs; run spam_project.py with the included dataset")
    data, split = metrics["data"], metrics["split"]
    by_label = metrics["by_label"]
    cm = metrics["confusion_matrix"]
    table = "".join(
        f'<tr><th scope="row">{LABEL_FA[label]} <bdi>({label})</bdi></th>'
        + "".join(f"<td>{pct(item[key])}</td>" for key in ("precision", "recall", "f1"))
        + f'<td>{fa(item["support"])}</td></tr>'
        for label, item in by_label.items()
    )
    context = {key: fa(data[key]) for key in
               ("raw_rows", "empty_removed", "conflicting_rows_removed", "duplicate_rows_removed", "clean_rows")}
    context.update(
        name=escape(args.name), student_id=escape(args.student_id),
        raw_ham=fa(data["raw_label_counts"]["ham"]), raw_spam=fa(data["raw_label_counts"]["spam"]),
        clean_ham=fa(data["clean_label_counts"]["ham"]), clean_spam=fa(data["clean_label_counts"]["spam"]),
        n_train=fa(split["train_rows"]), n_test=fa(split["test_rows"]),
        train_ham=fa(split["train_label_counts"]["ham"]), train_spam=fa(split["train_label_counts"]["spam"]),
        test_ham=fa(split["test_label_counts"]["ham"]), test_spam=fa(split["test_label_counts"]["spam"]),
        vocabulary=fa(metrics["vocabulary_size"]), accuracy=pct(metrics["accuracy"]),
        baseline=pct(metrics["majority_baseline_accuracy"]), macro_f1=pct(metrics["macro_f1"]),
        spam_f1=pct(by_label["spam"]["f1"]), spam_recall=pct(by_label["spam"]["recall"]),
        false_positive=fa(cm[0][1]), false_negative=fa(cm[1][0]), true_positive=fa(cm[1][1]),
        metric_rows=table,
        graphs_1="".join(graph_card(example, i) for i, example in enumerate(examples[:3], 1)),
        graphs_2="".join(graph_card(example, i) for i, example in enumerate(examples[3:], 4)),
    )
    template = Template((ROOT / "report_template.html").read_text(encoding="utf-8"))
    HTML(string=template.substitute(context), base_url=str(ROOT)).write_pdf(args.output)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
