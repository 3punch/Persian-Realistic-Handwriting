# راهنمای دیتاست Khayyam — آماده‌سازی و آموزش روی RTX 4060

دیتاست **Khayyam** (چاپ ۲۰۲۴): ~۴۸٬۰۰۰ تصویر کلمه (۸۵۰ کلاس)، ۳٬۲۰۰ **جمله‌ی خط‌به‌خط**،
۱٬۵۰۰ عدد، ۶٬۰۰۰ رقم، ۶۷٬۰۰۰ فرم حرف، ~۵۰۰ علامت حساب — از **۴۰۰ نویسنده‌ی واقعی**، اسکن ۳۰۰ DPI.
لایسنس: **CC BY-NC-SA 4.0** (فقط غیرتجاری).

- صفحه‌ی دیتاست: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910%2FDVN%2FWYRTKS
- مقاله: https://arxiv.org/abs/2406.01025

## ۱. دریافت رمز فایل (لازم است)

فایل zip رمزگذاری‌شده است و رمز را باید از نویسندگان بگیرید. پیش‌نویس ایمیل:

> **To:** pouryajafarzadeh@gmail.com
> **Subject:** Password request — Khayyam Offline Persian Handwriting Dataset
>
> Dear Dr. Jafarzadeh,
>
> I am working on a research project on Persian handwriting generation and
> recognition and would like to use the Khayyam dataset (Harvard Dataverse,
> doi:10.7910/DVN/WYRTKS) for non-commercial research purposes. Could you
> please provide the password for the dataset archive?
>
> Thank you for this valuable resource.
>
> Best regards

## ۲. دانلود و استخراج

1. فایل `Khayyam_Persian_Dataset_Password_Protected.zip` (حدود ۸۳۰MB) را از Dataverse دانلود کنید.
2. با رمز دریافتی استخراج کنید:
   ```bash
   unzip Khayyam_Persian_Dataset_Password_Protected.zip -d /path/to/khayyam
   ```

## ۳. بازرسی ساختار (اول از همه!)

ساختار دقیق پوشه‌ها فقط بعد از استخراج مشخص می‌شود:

```bash
.venv/bin/python scripts/prepare_khayyam.py --root /path/to/khayyam --inspect
```

خروجی را بفرستید تا نگاشت برچسب‌ها (اگر نام پوشه‌ها ایندکس عددی بود) و الگوی
شناسه‌ی نویسنده در فایل‌ها نهایی شود. اگر نام پوشه‌ها خودِ کلمه‌ی فارسی بود،
برچسب‌ها خودکار تشخیص داده می‌شوند.

## ۴. ساخت manifest آموزش

```bash
.venv/bin/python scripts/prepare_khayyam.py --root /path/to/khayyam \
    --out data/khayyam \
    --kinds words,sentences,numbers,signs \
    --writer-regex 'form(\d+)' \
    --val-frac 0.05
```

- `--kinds`: کدام بخش‌ها (پیش‌فرض: کلمات، جملات، اعداد، علائم — نه حروف/ارقام تکی)
- `--labels-map labels.csv`: اگر نام پوشه‌ها ایندکس عددی است: فایل CSV با ستون‌های `folder,text`
- `--writer-regex`: الگوی استخراج شناسه‌ی نویسنده از مسیر/نام فایل — **خیلی مهم**:
  برای آموزش «استایل بدون لو رفتن محتوا» به جفت‌های هم‌نویسنده نیاز است.
  اگر شناسه‌ها در دسترس نبودند، از `--style-mode occlude` استفاده می‌شود.

خروجی: `data/khayyam/manifest.jsonl` + `manifest.val.jsonl` + `summary.json`

## ۵. آموزش روی RTX 4060 (8GB)

نصب پیش‌نیازها روی سیستم خودتان (با اینترنت):

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[ocr]" pytest
# برای CUDA با pip معمولی: torch خودکار نسخه‌ی CUDA را نصب می‌کند
```

آموزش (پیشنهاد برای شروع):

```bash
.venv/bin/python scripts/train_generator.py \
    --manifest data/khayyam/manifest.jsonl \
    --val-manifest data/khayyam/manifest.val.jsonl \
    --out model_zoo/generator-khayyam \
    --steps 30000 --batch 16 --lr 2e-4 \
    --timesteps 1000 --base-ch 32 --style-dim 128 \
    --style-mode writer \
    --amp --save-every 1000
```

| مورد | مقدار | توضیح |
|---|---|---|
| VRAM | ~۳-۵GB | با `--amp` و batch 16 در ارتفاع ۶۴ به‌راحتی داخل ۸GB |
| زمان | ~۱-۲ ساعت برای ۳۰k قدم | تخمینی؛ ۱۰-۲۰ قدم/ثانیه |
| `--style-mode writer` | بهترین حالت | نیازمند شناسه‌ی نویسنده (مرحله‌ی ۳) |
| `--style-mode occlude` | جایگزین | اگر شناسه‌ها نبود؛ جلوی لو رفتن محتوا را می‌گیرد |
| ادامه‌ی آموزش | `--resume` | از `ckpt.pt` ادامه می‌دهد |

نکته‌ی VRAM: اگر Out-of-Memory گرفتید `--batch 8` و اگر باز هم لازم شد `--base-ch 24` را امتحان کنید.

## ۶. تولید نمونه

```bash
.venv/bin/python scripts/generate_line.py \
    --text "سلام دنیا این یک آزمون است" \
    --style data/processed/sample-riazi/lines/page-003-line-005.png \
    --ckpt model_zoo/generator-khayyam/ckpt.pt \
    --out outputs/khayyam-sample.png --steps 50
```

(مسیر `--style` را روی یک برش خط از دست‌خط خودتان بگذارید — خروجی با سبک همان خط تولید می‌شود.)

## ۷. قدم‌های بعدی

1. **شخصی‌سازی**: ادامه‌ی آموزش (fine-tune) با نمونه‌های دست‌خط خودتان + `--style-mode occlude`
   یا writer (چون همه‌ی نمونه‌ها متعلق به شماست).
2. **حلقه‌ی بازخورد OCR**: روی همان سیستم `scripts/download_weights.sh` را اجرا کنید
   (دسترسی به huggingface.co) تا وزن‌های TrOCR دانلود شود؛ بعد `prh ocr` و انتخاب
   best-of-N با امتیاز CER وصل می‌شود.
3. **داده‌ی خط‌به‌خط واقعی**: برای کیفیت صفحه‌ی کامل، جملات Khayyam + نمونه‌های خودتان
   (آزمون‌ها) را با هم ترکیب کنید.

## عیب‌یابی

| مشکل | راه‌حل |
|---|---|
| `no labeled records` | اول `--inspect`؛ اگر نام پوشه‌ها ایندکسی است `--labels-map` بدهید |
| Out of Memory | `--batch 8` یا `--base-ch 24` |
| خروجی تار/بی‌کیفیت | قدم‌ها را بیشتر کنید (۵۰k+)، `--base-ch 48`، مطمئن شوید writer درست استخراج شده |
| نویز پس‌زمینه در خروجی | طبیعی در مراحل اولیه؛ با آموزش بیشتر بهبود می‌یابد |
