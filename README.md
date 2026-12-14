# سیستم تشخیص اسپم با بیز ساده و جست‌وجوی حریصانه

پروژهٔ درس هوش مصنوعی — دانشگاه علامه طباطبایی، دانشکدهٔ کامپیوتر

این برنامه برای هر پیام انگلیسی، برچسب `spam` یا `ham` و واژه‌های مؤثر در تصمیم مدل را برمی‌گرداند. دادهٔ آموزشی طبق صورت پروژه از **پیامک** است، نه ایمیل واقعی؛ بنابراین نتایج آزمون را نباید به ایمیل‌ها یا پیام‌های فارسی تعمیم داد.

## اجرای پروژه

دستورها را داخل پوشهٔ `sms_spam_project` اجرا کنید. پروژه با Python 3.11 آزموده شده است. استفاده از محیط مجازی توصیه می‌شود.

```bash
python -m venv .venv
```

در لینوکس یا مک از `source .venv/bin/activate` و در PowerShell ویندوز از `.venv\Scripts\Activate.ps1` استفاده کنید. سپس:

```bash
python -m pip install -r requirements.txt
python spam_project.py
```

داده داخل بسته قرار دارد. پس از نصب وابستگی‌ها، آموزش، ارزیابی و رسم گراف‌ها به اینترنت نیاز ندارد. اجرای عادی فایل‌های `results/` را بازتولید می‌کند؛ با `--out` می‌توان پوشهٔ خروجی دیگری انتخاب کرد.

## دمو

```bash
python spam_project.py --message "Congratulations! Claim your free prize now"
python spam_project.py --message "Are we still meeting for dinner tonight?"
python spam_project.py --interactive --top-k 4
```

در حالت تعاملی `:q` را برای خروج وارد کنید. وزن مثبت به نفع اسپم و وزن منفی به نفع غیر اسپم است. هر وزن، نسبت درست‌نمایی لگاریتمی واژه ضربدر تعداد تکرار آن در پیام است. رتبه‌بندی با قدرمطلق وزن انجام می‌شود، اما **برچسب** با همهٔ واژه‌های شناخته‌شده تعیین می‌شود. اگر هیچ واژه‌ای در واژگان آموزش نباشد، برنامه این موضوع را اعلام می‌کند و تصمیم را فقط با پیشین کلاس‌ها می‌گیرد.

تابع دمو در خود اسکریپت نیز قابل فراخوانی است:

```python
from spam_project import DATA_PATH, SpamFilter, demo, load_data, split_data

data, _ = load_data(DATA_PATH)
train, _ = split_data(data)
model = SpamFilter(train)
result = demo(model, "Congratulations! Claim your free prize now", top_k=3)
```

## فایل‌های مهم

- `spam_project.py`: پیش‌پردازش، آموزش مدل، ارزیابی، جست‌وجو و دمو.
- `report.pdf`: گزارش فارسی با فرمول‌ها، جدول ارزیابی و پنج گراف؛ فیلدهای نام و شماره دانشجویی را قبل از تحویل تکمیل کنید.
- `data/SMSSpamCollection`: فایل خام رسمی؛ متن مجوز و انتساب در `data/UCI_README.txt`.
- `results/cleaned.csv`: دیتافریم پیش‌پردازش‌شده با دو ستون `text` و `label`.
- `results/evaluation.json` و `results/confusion_matrix.png`: نتایج واقعی مجموعهٔ آزمون.
- `results/decision_01.png` تا `results/decision_05.png`: پنج گراف؛ `results/examples.json` شامل متن اصلی، برچسب واقعی، پیش‌بینی و وزن‌های دقیق است.
- `test_spam_project.py`: آزمون‌های پاک‌سازی، عدم هم‌پوشانی متن، بهینگی انتخاب حریصانه و بازسازی امتیاز تصمیم.

```bash
python -m unittest -v
```

## ویرایش و بازسازی گزارش (اختیاری)

برای ساخت مجدد PDF، علاوه بر خروجی‌های اجرای عادی، به WeasyPrint و وابستگی‌های سیستمی آن و یک قلم فارسی (مانند Vazir، Tahoma یا DejaVu Sans) نیاز است. اگر محیط شما WeasyPrint را ندارد، [راهنمای نصب](https://doc.courtbouillon.org/weasyprint/stable/first_steps.html) را ببینید. متن گزارش در `report_template.html` قابل ویرایش است.

```bash
python -m pip install weasyprint==66.0
python build_report.py --name "ارمیاپارسامنش" --student-id "۴۰۳۱۳۱۳۲۰۰۲"
```

## منابع

- Almeida, T., & Hidalgo, J. (2012). *SMS Spam Collection*. UCI Machine Learning Repository. [DOI: 10.24432/C5CC84](https://doi.org/10.24432/C5CC84) · [آرشیو داده](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip)
- Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the study of SMS spam filtering: new collection and results*. ACM DocEng.
- [راهنمای Naive Bayes در scikit-learn](https://scikit-learn.org/1.5/modules/naive_bayes.html#multinomial-naive-bayes)
