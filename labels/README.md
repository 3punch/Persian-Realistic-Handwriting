# برچسب‌های دست‌خط کاربر (labels/)

این پوشه رونوشت (transcription) خطوط دست‌نویسِ کاربر است — پایه‌ی
personalization برای هر دو مدل (تولیدگر و TrOCR).

- **`user-handwriting.jsonl`** — خطوط خوانده‌شده با اطمینان high/medium.
  برای fine-tune تولیدگر قابل استفاده است؛ برای TrOCR فقط ردیف‌های `high`.
- **`user-handwriting-review.jsonl`** — خطوط با اطمینان low؛ **پیش از هر
  استفاده‌ی آموزشی باید توسط کاربر تأیید/اصلاح شود.**
- تصاویر خطوط در `data/processed/sample-riazi/lines/` (از PDFهای
  `data/raw/` با `prh prepare` دوباره تولید می‌شوند).

قالب هر ردیف: `image`, `text`, `writer`, `confidence` (high|medium|low),
`note`, `split`.

خطوط بدون متن (کادر، خط‌کشی، موج‌دار، فوتر) عمداً کنار گذاشته شده‌اند.

هر نمونه‌ی جدید از دست‌خط کاربر را با همین قالب به `user-handwriting.jsonl`
اضافه کنید (Persian digits برای اعداد، بدون نرمال‌سازیِ املای نویسنده).
