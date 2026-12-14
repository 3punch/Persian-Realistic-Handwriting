# سند تحقیق فنی — تولید دست‌خط واقع‌گرایانه‌ی فارسی (Handwritten Text Generation)

> وضعیت: مرحله‌ی تحقیق پیش از پیاده‌سازی | شاخه: `arena/b20e3a2b-persian-realistic-handwriting`
> جمع‌بندی انتخاب‌های کاربر: **اولویت با مدل تولید (style encoder + diffusion)**، ورودی/خروجی **عکس/PDF → عکس صفحه‌ی دست‌نویس**، سبک هدف **دست‌خط روزمره (نسخِ دست‌نویس، نه نستعلیق)**، روش **OCR + AI واقعی (نه ساخت فونت)**.

---

## ۱. جمع‌بندی: آیا شدنیه؟

**بله.** این مسئله در ادبیات تحقیقاتی «Handwritten Text Generation (HTG) / Handwriting Style Transfer» نامیده می‌شود و SOTA فعلی‌اش مبتنی بر مدل‌های Diffusion است. یک خط لوله‌ی کامل شامل این اجزاست:

1. **پیش‌پردازش** تصویر نمونه‌ی کاربر (deskew، حذف نویز، جداکردن خطوط/کلمات)
2. **OCR/HTR** برای خواندن نمونه و داوری خروجی (حلقه‌ی بازخورد cycle-consistency)
3. **Style Encoder** برای استخراج سبک دست‌خط از چند خط نمونه (one-shot تا few-shot)
4. **مدل Diffusion شرطی** برای تولید متن هدف با سبک استخراج‌شده
5. **چیدمان صفحه** (راست‌به‌چپ، فاصله‌ی سطرها، بافت کاغذ) و خروجی PNG/PDF

نکته‌ی کلیدی: **هیچ‌کدام از این مراحل «ساخت فونت» نیست.** حتی در مدل‌هایی که از یک تصویر glyph (شکل چاپی متن) به‌عنوان *شرط* استفاده می‌کنند، خروجی توسط شبکه‌ی عصبی تولید می‌شود و فونت صرفاً نقش «راهنمای چیدمان حروف» را دارد — نه ظاهر نهایی.

**شکاف تحقیقاتی = فرصت:** مدل‌های قوی HTG (One-DM، DiffBrush، DiffusionPen) روی انگلیسی/چینی/ژاپنی آموزش دیده‌اند. برای فارسی هیچ مدل diffusion مدرنی وجود ندارد؛ کارهای قبلی فارسی (Ahmadian و همکاران، IJDAR 2020؛ Fouladi، 2015) مبتنی بر قالب/فونت و تبدیل گرافی بوده‌اند. ساخت نسخه‌ی فارسیِ این معماری‌ها، هم از نظر فنی عملی و هم نو است.

---

## ۲. نقشه‌ی مدل‌های نسل جدید

| مدل | انتشار | سطح تولید | شات | معماری | لایسنس | وزن آماده | نکات مهم |
|---|---|---|---|---|---|---|---|
| **[DiffBrush](https://github.com/dailenson/DiffBrush)** | ICCV 2025 | **کل خط** (1024×64) | **1** | SD VAE+UNet + تفکیک سبک از محتوا (masking ستونی/سطری) + دیسکریمناتور خط و کلمه | MIT | ✅ | **SOTA فعلی**: روی IAM در حالت one-shot نسبت به One-DM حدود ۵۹٪ CER کمتر (8.59 در برابر 20.91). خروجی مستقیماً «خط متن» است → دقیقاً بلوک سازنده‌ی صفحه‌ی ما |
| **[One-DM](https://github.com/dailenson/One-DM)** | ECCV 2024 | کلمه | **1** | Diffusion + ماژول Style-Enhanced (اجزای فرکانس بالا برای استخراج سبک) | MIT | ✅ | آموزش 4×GPU (11GB+ به ازای هر کدام)؛ fine-tune روی داده‌ی شخصی با ~۱۰ نمونه ممکن است؛ en/zh/ja |
| **[DiffusionPen](https://github.com/koninik/DiffusionPen)** | ECCV 2024 | کلمه | 5 | LDM مبتنی بر SD-1.5 + style encoder ترکیبی (metric learning + classification) | MIT | ✅ (HuggingFace) | سبک‌های دیده‌نشده را هم تولید می‌کند؛ interpolation/mixing سبک؛ مناسب‌ترین گزینه برای fine-tune با منابع محدود |
| **[SDT](https://github.com/dailenson/SDT)** | CVPR 2023 | کلمه | few-shot | Transformer با تفکیک سبک نویسنده/کاراکتر | MIT | ✅ | 1.4k star؛ baseline قوی |
| **HWT** | ICCV 2021 | کلمه | few-shot | Transformer + GAN + recognizer | — | ✅ | [کد](https://github.com/ankanbhunia/Handwriting-Transformers) |
| **[AnyText](https://github.com/tyxsspa/AnyText) / [AnyText2](https://github.com/tyxsspa/AnyText2)** | ICLR 2024 | متن چندخطه در تصویر | — | SD + شرط glyph (با PP-OCRv3) + loss ادراکی OCR | Apache-2.0 | ✅ | **پشتیبانی رسمی از عربی** و چند زبان دیگر؛ عالی برای کنترل دقیق محتوای متنی؛ اما سبک خروجی بیشتر «متن در صحنه» است تا دست‌خط شخصی — به‌عنوان baseline/جزء کنترل محتوا مفید است |
| GANwriting / SmartPatch / VATr / WordStylist | 2020–2023 | کلمه | 5–15 | GAN / Transformer / Diffusion | — | ✅ | baselineهای مقالات DiffusionPen |

**امتیازدهی برای نیاز ما (تولید خط/صفحه‌ی فارسی با سبک کاربر):**

- **گزینه‌ی اول: DiffBrush** — چون (۱) سطح تولیدش «خط» است و خروجی صفحه از کنار هم گذاشتن خطوط ساخته می‌شود، (۲) در حالت one-shot هم SOTA است (دقیقاً سناریوی «یک فایل از کاربر»)، (۳) MIT و وزن آماده دارد، (۴) دیسکریمناتور محتوایی (OCR-based) داخل مدل دارد که با فلسفه‌ی «OCR واقعاً کار کند» هم‌راستاست.
- **گزینه‌ی جایگزین (منابع محدود): DiffusionPen** — مبتنی بر SD-1.5، fine-tune ساده‌تر، سبک‌های unseen را خوب می‌گیرد.
- **گزینه‌ی کمکی: AnyText** — برای شرط‌دهی دقیق محتوای متنی (glyph rendering چندزبانه) قابل قرض گرفتن است.

### آموزش و منابع محاسباتی (تخمین)

| کار | منبع |
|---|---|
| استنتاج (تولید) | 1× GPU با 8GB+ VRAM (DDIM 50 قدم) |
| fine-tune مدل روی داده‌ی فارسی | 1× GPU 24GB (با gradient checkpointing) تا 4× GPU — چند روز |
| آموزش DiffBrush از صفر | ~4 روز روی 8× RTX 4090 (فقط در صورت لزوم) |
| آموزش One-DM از صفر | 4× GPU با 11GB+ |

---

## ۳. دیتاست‌های فارسی و عربی

### فارسی (ستون فقرات داده‌ی آموزش)

| دیتاست | محتوا | حجم | نویسندگان | دسترسی / لایسنس | کاربرد برای ما |
|---|---|---|---|---|---|
| **[Khayyam](https://github.com/pouryajafarzadeh/Khayyam-Offline-Persian-Handwriting-Dataset)** (2024، [arXiv:2406.01025](https://arxiv.org/abs/2406.01025)) | کلمه/حرف/رقم | 44k کلمه، 60k حرف، 6k رقم | **400** | Harvard Dataverse (830MB) — CC BY-NC-SA 4.0؛ پسورد با ایمیل نویسنده | **بهترین گزینه**: تنوع نویسنده بالا → آموزش style encoder |
| **IfN/Farsi** (2008) | نام شهرهای ایران | 7,271 کلمه (23.5k زیرکلمه، 43.5k حرف) | ~600 | درخواست ایمیلی، تحقیقاتی-آکادمیک | GT غنی (ترتیب حروف، نقاط، PAW) |
| **PHCWT** (2017) | حرف/کلمه/متن | 51,200 حرف + 3,600 کلمه + 400 متن | 400 | در دسترس محققان | حالت‌های ۴گانه‌ی حروف (اول/میانی/آخر/مجرد) → عالی برای یادگیری اتصالات |
| **PHTD** | سند/خط متن | 140 سند، 1,787 خط، 27,073 کلمه | 40 | آکادمیک | **سطح خط** برای DiffBrush |
| **FHT** (2009) | فرم دست‌نویس متن | 1,000 فرم | ~2,600 | درخواستی | متن آزاد خط‌به‌خط |
| **HaFT** (2013) | صفحه‌ی متن آزاد | 1,800 صفحه | 600 | عمدتاً محدود/خصوصی | شناسایی نویسنده، متن آزاد |
| **Sadri** | فرم‌های جامع | 3,500 فرم | 500 | وب (نیاز به بررسی لایسنس) | ارقام/حروف/کلمات/متن آزاد |
| HODA (2005) | رقم | 102,352 | ~2,000 | آزاد آکادمیک | فقط ارقام |
| IFHCDB (2006) | حرف جدا | 52,380 حرف + 17,740 رقم | — | آزاد آکادمیک | حروف جدا (تنوع پایین) |

### عربی (انتقال دانش — به‌دلیل شباهت خط)

| دیتاست | حجم | نویسندگان | دسترسی |
|---|---|---|---|
| **IFN/ENIT** | 26,459 کلمه | 411 | آزاد برای تحقیقات غیرتجاری |
| **OpenHaRT** | 710,892 کلمه / 32k خط | — | عمومی |
| **KHATT** | 1,000 فرم/صفحه | 1,000 | تحقیقاتی |

نکته: واژگان IFN/ENIT شهرهای تونس است و حروف فارسیِ «پ چ ژ گ» را پوشش نمی‌دهد؛ بنابراین **داده‌ی فارسی حتماً لازم است** و داده‌ی عربی فقط برای پیش‌آموزش ارزش دارد.

### مصنوعی (برای بوت‌استرپ)

- **[`saeid1999/fa-en-ar-handwritten-ocr-v1`](https://huggingface.co/datasets/saeid1999/fa-en-ar-handwritten-ocr-v1)** (HuggingFace): ~24k خط + 16.5k نسخه‌ی augmented + 177k کلمه، با 45 «نویسنده‌ی» مصنوعی، GT چهارفرمتی (IAM-TSV، JSONL، PAGE-XML، COCO) و **کد آماده‌ی fine-tune TrOCR**. ترکیبی از فارسی/عربی/انگلیسی با تخریب‌های واقع‌گرایانه (بافت کاغذ، نور، خطای اسکن). برای راه‌اندازی OCR و pipeline بدون معطلی عالی است.

> **روش استفاده‌ی پیشنهادی:** پیش‌آموزش روی داده‌ی مصنوعی + IAM/IFN-ENIT (انتقال دانش)، سپس fine-tune روی Khayyam + IfN/Farsi + PHTD/PHCWT. این ترتیب، نیاز به GPU را از «هفته‌ها» به «روزها» کاهش می‌دهد.

---

## ۴. OCR فارسی (حلقه‌ی بازخورد و خواندن نمونه)

| گزینه | لایسنس | نکات |
|---|---|---|
| **TrOCR** (`microsoft/trocr-base-handwritten`) + fine-tune فارسی | MIT (base) | روش‌های fine-tune فارسی عمومی موجود است (مثل [RealSinaEslami/TrOCR](https://github.com/RealSinaEslami/TrOCR))؛ نرمال‌سازی ضروری: «ي→ی»، «ك→ک»، اعراب، نیم‌فاصله (ZWNJ) |
| **PaddleOCR** (PP-OCRv5/v6) | Apache-2.0 | detector + recognizer، سبک، مناسب لبه‌ی خطوط/چیدمان |
| مدل‌های VLM (مثل Qwen3-VL) | — | خواندن کل صفحه در یک پاس؛ برای OCR نمونه‌ی کاربر راحت، اما کندتر و گران‌تر |

**نقش OCR در پروژه («واقعاً AI»):**
1. خواندن متن نمونه‌ی کاربر (اختیاری برای اعتبارسنجی)
2. **داوری خروجی**: CER/WER بین OCR خروجی و متن هدف → بهترین از N تولید (best-of-N) انتخاب می‌شود یا دوباره نمونه‌برداری می‌شود. این دقیقاً همان مکانیزمی است که داخل DiffBrush/One-DM (دیسکریمناتور مبتنی بر OCR) و معیارهای ارزیابی (D_CER) به‌کار می‌رود.

---

## ۵. ملاحظات فنی اختصاصی فارسی

1. **حروف متصل و حالت‌های ۴گانه** (اولی/میانی/آخری/مجرد): تولید حرف‌به‌حرف خراب می‌شود. راه‌حل: **شرط glyph رندرشده با shaping درست** (HarfBuzz/raqm از طریق PIL یا FriBidi) — تصویر شرط، شکلِ درستِ اتصالات را دارد و مدل diffusion فقط «ظاهر دست‌نویس» (شیب، ضخامت، لبه، فشار) را روی آن می‌نشاند. این یکی از مهم‌ترین تصمیمات معماری ماست.
2. **راست‌به‌چپ (RTL) و نیم‌فاصله (ZWNJ)**: در tokenizer و رندر شرط باید لحاظ شوند؛ در OCR و ارزیابی هم نرمال‌سازی می‌خواهند.
3. **ارقام فارسی/عربی و علائم**: در charset مدل باید باشند.
4. **دست‌خط روزمره (هدف فعلی)**: نسخِ دست‌نویس با تنوع بالای داده‌های فوق قابل پوشش است. **نستعلیق خارج از محدوده‌ی MVP** است (نیازمند داده‌ی تخصصی، کارهای هنری-تحقیقاتی مانند StyleGAN2 روی Nas4-60k).
5. **خروجی صفحه**: مدل خط تولید می‌کند (مثلاً 1024×64)؛ صفحه با یک لایه‌ی چیدمان ساده (فاصله‌ی سطرها، حاشیه، تراز راست، اریب خطوط baseline wobble) ساخته می‌شود — ارزان و مؤثر.

---

## ۶. نقشه‌ی راه پیشنهادی و تخمین تلاش

| فاز | محتوا | خروجی | تخمین |
|---|---|---|---|
| **۰ — داده و OCR پایه** | گردآوری Khayyam / IfN-Farsi / PHTD / PHCWT + دیتاست مصنوعی HF؛ پیش‌پردازش (deskew، برش خطوط)؛ آموزش TrOCR فارسی | خط لوله‌ی OCR با CER گزارش‌شده | 1–2 هفته |
| **۱ — ژنراتور خط** | fine-tune DiffBrush (یا DiffusionPen) روی داده‌ی فارسی؛ تطبیق charset و شرط glyph با shaping فارسی | تولید تک‌خط با سبک نمونه | 2–4 هفته |
| **۲ — شخصی‌سازی + صفحه** | style encoder از نمونه‌ی کاربر (one/few-shot)؛ چیدمان صفحه‌ی RTL؛ ترکیب خطوط | عکس/PDF صفحه‌ی دست‌نویس | 1–2 هفته |
| **۳ — بازخورد OCR + کیفیت** | best-of-N با امتیاز CER؛ پس‌پردازش (بافت کاغذ، جوهر) | خروجی نهایی قابل ارائه | 1–2 هفته |

**جمع تخمین: ~5–10 هفته** با فرض یک GPU کلاس 24GB و دسترسی به دیتاست‌ها.

---

## ۷. ریسک‌ها و تصمیمات باز

| ریسک | تأثیر | راه‌کار |
|---|---|---|
| دسترسی به دیتاست‌ها (پسورد Khayyam با ایمیل؛ IfN درخواستی؛ لایسنس غیرتجاری) | تأخیر در فاز ۰ | شروع با دیتاست مصنوعی HF + IFN/ENIT؛ درخواست‌ها همزمان ارسال شوند |
| اتصالات فارسی در داده‌ی کم | کیفیت حروف متصل | شرط glyph با shaping + oversampling ترکیب‌های نایاب |
| انتقال ضعیف style encoder از لاتین به فارسی | شباهت سبکی کم | آموزش style encoder روی نویسندگان Khayyam (400 نویسنده) |
| نیاز به GPU زیاد برای آموزش از صفر | هزینه/زمان | مسیر fine-tune از وزن‌های آماده (IAM) — نه آموزش از صفر |
| نستعلیق | خارج از scope | صراحتاً در MVP پشتیبانی نمی‌شود |

**تصمیمات پیشنهادی برای تأیید:**
1. مدل پایه: **DiffBrush** (خط‌به‌خط، one-shot، MIT)؛ جایگزین: DiffusionPen
2. داده: **Khayyam + IfN/Farsi + PHTD/PHCWT** + مصنوعی HF؛ انتقال از IAM و IFN/ENIT
3. OCR بازخورد: **TrOCR** fine-tune فارسی (نرمال‌سازی ی/ک و ZWNJ)
4. خروجی MVP: خط → صفحه با چیدمان RTL ساده

---

## ۸. منابع

- One-DM (ECCV 2024): https://github.com/dailenson/One-DM — [Springer](https://link.springer.com/chapter/10.1007/978-3-031-73636-0_24)
- DiffBrush (ICCV 2025): https://github.com/dailenson/DiffBrush — [CVF](https://openaccess.thecvf.com/content/ICCV2025/html/Dai_Beyond_Isolated_Words_Diffusion_Brush_for_Handwritten_Text-Line_Generation_ICCV_2025_paper.html) — [arXiv:2508.03256](https://arxiv.org/abs/2508.03256)
- DiffusionPen (ECCV 2024): https://github.com/koninik/DiffusionPen — [arXiv:2409.06065](https://arxiv.org/pdf/2409.06065)
- SDT (CVPR 2023): https://github.com/dailenson/SDT
- HWT (ICCV 2021): https://github.com/ankanbhunia/Handwriting-Transformers
- AnyText (ICLR 2024): https://github.com/tyxsspa/AnyText — [arXiv:2311.03054](https://arxiv.org/html/2311.03054v5) — AnyText2: [arXiv:2411.15245](https://arxiv.org/html/2411.15245v1)
- Khayyam dataset: https://github.com/pouryajafarzadeh/Khayyam-Offline-Persian-Handwriting-Dataset — [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi%3A10.7910%2FDVN%2FWYRTKS) — [arXiv:2406.01025](https://arxiv.org/abs/2406.01025)
- دیتاست مصنوعی fa/en/ar: https://huggingface.co/datasets/saeid1999/fa-en-ar-handwritten-ocr-v1
- فهرست دیتاست‌های فارسی: https://github.com/MasoudKaviani/awesome-persian-datasets
- IfN/Farsi: [متن مقاله (PDF)](http://www.iapr-tc11.org/archive/icfhr2008/Proceedings/papers/cr1093.pdf) | IFN/ENIT: http://www.ifnenit.com
- PHCWT: https://ieeexplore.ieee.org/document/8342357 | HaFT: [ResearchGate](https://www.researchgate.net/publication/271546812_HaFT_A_handwritten_Farsi_text_database)
- کارهای قبلی فارسی (روش مبتنی بر قالب/فونت — دقیقاً آنچه نمی‌خواهیم): Ahmadian, Fouladi, Araabi, «Model-based Persian calligraphy synthesis», IJDAR 2020 — [Springer](https://link.springer.com/article/10.1007/s10032-020-00353-1)
- Fine-tune TrOCR فارسی: https://github.com/RealSinaEslami/TrOCR
- مرور نظام‌مند تولید دست‌خط عربی: [IJACSA 2025](https://thesai.org/Publications/ViewPaper?Volume=16&Issue=3&Code=ijacsa&SerialNo=81)
