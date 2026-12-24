# Smart RGB01 · בדיקת EuroSAT RGB ללא אימון מומחים

[הכנה ב־CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/smart_rgb_prepare.ipynb) · [הרצה ב־L4 או A100](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/smart_rgb_queue.ipynb) · [קוד הבדיקה](../experiments/smart_rgb/)

## מה נבדק

שלושת מומחי ה־LoRA שבחר [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) הם ConvNeXt Tiny, ‏DINOv2 Large ו־DINOv2 Base. נבדקות שתי מדיניויות קבועות מראש, הקסקדה המקורית מ־final_router.json ו־Router V2 מ־router_v2.json. אין התאמה של הספים, סדר המומחים, מתאמי LoRA או ראשי הסיווג השמורים.

| פלט | משקלים וקלט | משמעות |
|---|---|---|
| archived_jpeg_seed42 | שחזור מתחזיות Smart02 על JPEG | אימות הדוח ההיסטורי של הראוטר (98.65%) ושל Router V2. [גרסת Smart02](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/ab741cc/experiments/arena/__init__.py#L171) הסירה את המשקלים לאחר החיזוי |
| original_heads | [Champions01](CHAMPIONS.md), זרעים 137 ו־2026, שישה קובצי משקלים | חיזוי מהייצוג הקפוא באמצעות כל ראש שמור. הקלט הוא ערוצי RGB מ־EuroSAT של TorchGeo אחרי נרמול לפי ערוץ. ההבדל מול JPEG עשוי לשנות ביצועים |
| linear_probes | אותם שישה מקודדים קפואים וקלט TorchGeo | לכל מומחה מותאם רק מסווג ליניארי חדש דרך geo-eval-harness 0.5.0. חישוב הראוטרים על הסתברויות המסווגים הוא בדיקה נוספת שלנו |

בכל אחת משתי הבדיקות החדשות יש תוצאות לשני זרעים וממוצע לכל מומחה ולכל ראוטר. מספרי הקריאות מדומים מתחזיות מחושבות מראש. אין מדידת חיסכון בזמן אמת. הזרע ההיסטורי נשאר מחוץ לממוצעים.

## פרשנות

בבדיקת החלוקה נדרשת התאמה של שלושת קובצי החלוקה לפי SHA-256, שמות התמונות, התוויות והיעדר חפיפה. TorchGeo קורא B04/B03/B02, מגדיל ל־224 ב־bilinear ומחיל bandspec_zscore פעם אחת. המסווגים הליניאריים משתמשים ב־16,200 תמונות אימון, 5,400 אימות, 40 ערכי C, אימון חוזר על אימון ואימות, 5,400 במבחן, זרע 0 ו־200 דגימות bootstrap. את הבדיקות מריצים מול [רתמת ההערכה](https://github.com/torchgeo/geo-eval-harness) עם [החלוקה הקבועה](https://huggingface.co/datasets/torchgeo/eurosat/tree/1ce6f1bfb56db63fd91b6ecc466ea67f2509774c).

**המומחים כבר השתמשו בתוויות EuroSAT באימון ובבחירה.** לכן צריך לדווח את התוצאות תחת התאמה מפוקחת ל־EuroSAT בנפרד מ[דירוג ההעברה של RGB01](FLAGSHIP_RGB02_HE.md). הראוטר משלב תחזיות של כמה מומחים ואינו מסווג ליניארי יחיד. אין הגשה חיצונית.

## הרצה

1. השתמשו באותו Drive שבו נמצאות התיקיות `MyDrive/OpenAerialAI/flagship-v1` ו־`MyDrive/OpenAerialAI/adaptation-v1`. נדרשת הכנת TorchGeo הקיימת של RGB01. אין צורך להריץ את RGB02 או את האימונים הישנים.
2. לאחר בדיקת [מקורות המשקלים](ARENA.md) ו[נתוני TorchGeo](FLAGSHIP_RUN_HE.md), בשתי המחברות הגדירו `SOURCE_AND_WEIGHT_REVIEW = True`. השאירו את יתר ההגדרות. הפעילו Run all תחילה ב־CPU. חכו ל־`Ready for Smart RGB GPU` ולסנכרון Drive.
3. הפעילו Run all בתור GPU. ברירת המחדל היא 90 דקות עבודה אחרי ההתקנה, ללא מגבלת CU. לעצירה לחצו Stop פעם אחת, המתינו ל־Paused ולסנכרון, ונתקו ידנית. חזרו לאותה מחברת מאותה גרסה להמשך. אפשר לעבור בין L4 ל־A100 באותן גרסאות תוכנה. התור מדלג על מומחים גמורים וממחזר חלוקות שהושלמו. חלוקה או סריקת C חלקית עשויות לחזור.
4. התיקייה הפרטית היא `flagship-v1/runs/smart-rgb01/`. קובץ השחזור הוא `replay42.json`. בזמן ההרצה בדקו את `progress.json` ובסיום את `summary.json`. לכל מומחה נשמרים גם CSV, מאפיינים ומשקלי המסווגים החדשים. הלוגים ב־`flagship-v1/logs/smart-rgb/`. לצורך סקירה מספיק הסיכום. שמרו את המשקלים, המאפיינים והלוגים בפרטיות.

ההכנה בודקת את `dg-v1/data`, את קובצי הבסיס ב־`hl-v1/data` וב־`arena-v1`, את הראוטר ב־`arena-v1/smart-runs/smart02/eurosat-full-42`, את `champions-v1/data` ואת `champions-v1/runs/champions01` תחת adaptation-v1. נדרשים weights.json ושני העותקים של כל מומחה בתיקיות `eurosat-champions-137` ו־`eurosat-champions-2026`. בהיעדר קובץ או באי־התאמה ההכנה נעצרת לפני הקצאת GPU. אין אימון חלופי אוטומטי. גרסת timm בבדיקה היא 1.0.22 עקב דרישת הרתמה לגרסה 1.0.20 ומעלה, לעומת 1.0.15 ב־Champions01. ההכנה דורשת התאמה מלאה של הפרמטרים ומבצעת חיזוי בדיקה על CPU.
