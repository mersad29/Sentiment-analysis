# ساختار پروژه تحلیل احساسات (Sentiment Analysis)

- **مخزن:** [mersad29/Sentiment-analysis](https://github.com/mersad29/Sentiment-analysis)
- **شاخه بررسی‌شده:** `main`
- **هدف:** طبقه‌بندی احساسات نظرات فارسی محصولات دیجی‌کالا به دو کلاس مثبت و منفی و مقایسه چند الگوریتم یادگیری ماشین و یادگیری عمیق.

## ۱. نمای کلی ساختار

```text
Sentiment-analysis/
├── .gitignore
├── Test.py
├── algorithms.py
├── analyze_logistic_regression_errors.py
├── compare.py
├── requirements.txt
├── final_best_lstm_model.metadata.json
├── data/
│   └── digikala_150k.csv
├── assets/
│   ├── algorithm_metrics_comparison.png
│   ├── logistic_regression_confusion_matrix.png
│   └── lstm_confusion_matrix.png
├── confusion_matrices/
│   ├── bilstm_confusion_matrix.csv
│   ├── logistic_regression_confusion_matrix.csv
│   ├── naive_bayes_confusion_matrix.csv
│   ├── random_forest_confusion_matrix.csv
│   └── svm_confusion_matrix.csv
├── logistic_regression_error_clusters.csv
├── logistic_regression_error_summary.json
├── logistic_regression_misclassified_test.csv
├── model_accuracy_history.csv
└── model_metrics_comparison.csv
```

## ۲. فایل‌های اصلی و مسئولیت آن‌ها

| فایل | نقش |
|---|---|
| `algorithms.py` | اسکریپت اصلی آموزش؛ داده‌ها را پاک‌سازی و نرمال‌سازی می‌کند، مجموعه‌های آموزش/اعتبارسنجی/آزمون را می‌سازد، پنج مدل را آموزش می‌دهد و خروجی‌های مدل و معیارها را ذخیره می‌کند. |
| `compare.py` | مدل‌های ذخیره‌شده را بارگذاری و اعتبارسنجی می‌کند، عملکرد آن‌ها را روی مجموعه اعتبارسنجی مشترک مقایسه می‌کند و گزارش‌ها، ماتریس‌های درهم‌ریختگی و نمودار مقایسه را تولید می‌کند. |
| `Test.py` | نمونه‌ای برای استفاده عملی از مدل ذخیره‌شده Logistic Regression؛ متن نظر را دریافت/پاک‌سازی کرده و برچسب احساس و احتمال پیش‌بینی را نمایش می‌دهد. |
| `analyze_logistic_regression_errors.py` | خطاهای مدل Logistic Regression را روی مجموعه آزمون بررسی می‌کند؛ نمونه‌های اشتباه، نوع خطا و خوشه‌های محتوایی آن‌ها را استخراج و ذخیره می‌کند. |
| `requirements.txt` | وابستگی‌های پایتون پروژه را فهرست می‌کند. |
| `final_best_lstm_model.metadata.json` | فراداده مدل BiLSTM، شامل شناسه اثرانگشت داده‌های آموزش و اعتبارسنجی، تنظیمات تقسیم داده و هش فایل مدل را نگه می‌دارد. |

## ۳. داده‌ها و خروجی‌ها

### داده ورودی

- `data/digikala_150k.csv`: مجموعه نظرات دیجی‌کالا؛ ستون‌های `body` و `label` در کد اصلی استفاده می‌شوند.
- پیش‌پردازش شامل نرمال‌سازی فارسی با Parsivar، حذف URL و نویسه‌های نامطلوب، کاهش کشیدگی حروف، حذف متن‌های خالی و داده‌های دارای برچسب نامعتبر، و حذف موارد تکراری یا دارای برچسب متناقض است.

### مدل‌های پیاده‌سازی‌شده

1. **BiLSTM** با TensorFlow/Keras و لایه‌های Embedding و Bidirectional LSTM.
2. **SVM** با پیاده‌سازی LinearSVC.
3. **Logistic Regression**.
4. **Random Forest**.
5. **Naive Bayes** از نوع MultinomialNB.

چهار مدل کلاسیک از ویژگی‌های TF-IDF استفاده می‌کنند. در کد، تقسیم داده به‌صورت طبقه‌بندی‌شده و با نسبت ۸۰٪ آموزش، ۱۰٪ اعتبارسنجی و ۱۰٪ آزمون و `random_state=42` انجام می‌شود.

### فایل‌های خروجی و گزارش

- `model_accuracy_history.csv`: معیارهای اعتبارسنجی مدل‌ها.
- `model_metrics_comparison.csv`: جدول معیارهای مقایسه مدل‌ها.
- `confusion_matrices/`: ماتریس‌های درهم‌ریختگی ذخیره‌شده به CSV.
- `assets/`: نمودارهای تصویری مقایسه و ماتریس‌های درهم‌ریختگی.
- `logistic_regression_misclassified_test.csv`: نمونه‌های آزمون که Logistic Regression اشتباه طبقه‌بندی کرده است.
- `logistic_regression_error_clusters.csv`: خوشه‌بندی محتوایی خطاها.
- `logistic_regression_error_summary.json`: خلاصه آماری خطاهای مدل.

## ۴. کتابخانه‌ها و فناوری‌ها

وابستگی‌های اعلام‌شده در `requirements.txt` عبارت‌اند از:

- **Pandas و NumPy:** پردازش داده و محاسبات عددی.
- **Scikit-learn:** پیش‌پردازش ویژگی‌ها، تقسیم داده، الگوریتم‌های کلاسیک و ارزیابی.
- **TensorFlow:** ساخت و آموزش مدل BiLSTM.
- **Parsivar:** نرمال‌سازی متن فارسی.
- **Matplotlib و Seaborn:** ترسیم نمودارها.
- **PyTorch، Transformers و Datasets:** در فایل وابستگی‌ها فهرست شده‌اند؛ در فایل‌های اصلی بررسی‌شده، نقش مستقیم آن‌ها در جریان اصلی آموزش مشخص نیست.

## ۵. ترتیب اجرای پیشنهادی

1. نصب وابستگی‌ها: `pip install -r requirements.txt`
2. اطمینان از قرار داشتن فایل داده در مسیر `data/digikala_150k.csv`.
3. اجرای `python algorithms.py` برای آموزش مدل‌ها و تولید فایل‌های مدل و معیارها.
4. اجرای `python compare.py` برای مقایسه مدل‌های ذخیره‌شده.
5. اجرای `python Test.py` برای آزمایش نظرهای نمونه با مدل Logistic Regression.
6. اجرای `python analyze_logistic_regression_errors.py` برای تحلیل خطاهای Logistic Regression روی مجموعه آزمون.

## ۶. نکات قابل توجه در ساختار فعلی

- در ساختار شاخه `main` که بررسی شد، فایل‌های وزن/مدل مانند `*.pkl` و `final_best_lstm_model.keras` دیده نمی‌شوند؛ با این حال اسکریپت‌های مقایسه و تست برای اجرا به این فایل‌های تولیدشده نیاز دارند. بنابراین ابتدا باید آموزش با `algorithms.py` انجام شود یا فایل‌های مدل از منبع معتبر در مسیر ریشه قرار گیرند.
- فایل `README.md` در فهرست فعلی ریشه مشاهده نشد؛ این سند برای معرفی پروژه، نصب و راه‌اندازی سریع مفید است.
- بهتر است فایل‌های مدل حجیم و خروجی‌های موقت از کد منبع تفکیک شوند و روش دریافت/تولید آن‌ها مستند شود.
- برای اجرای بازتولیدپذیر، نسخه دقیق کتابخانه‌ها در فایل وابستگی‌ها تثبیت شود؛ در حال حاضر نسخه‌ها مشخص نشده‌اند.

## ۷. جمع‌بندی

ساختار پروژه حول یک خط لوله تحلیل احساسات فارسی شکل گرفته است: داده نظرات دیجی‌کالا ابتدا پاک‌سازی می‌شود، سپس پنج الگوریتم در دو گروه کلاسیک و یادگیری عمیق آموزش داده می‌شوند. اسکریپت‌های جداگانه برای مقایسه عملکرد، آزمایش پیش‌بینی روی نظرات جدید و تحلیل خطاها در نظر گرفته شده‌اند. فایل `algorithms.py` هسته آموزش پروژه و `compare.py` بخش اصلی ارزیابی و مقایسه است.
