# Auto01 על קבוצות מבחן חיצוניות

## תוצאות הריצה שהושלמה ב־24 בדצמבר 2026

הרצה ישירה של Auto01 בזרע 137. גיבוב SHA-256 של הסיכום הפרטי הוא `e60a64380a648106c996b8c15b6bd4934b9d5cd9e00ed196b773ce9949f02369`. [המשך ל־Auto02](NEXT_RELEASE_HE.md).

| מבחן | מדד | תוצאה | רווח סמך 95% | פלט חסר או מחוץ למילון |
|---|---|---:|---|---:|
| EuroSAT RGB | דיוק | 96.87% | 96.37–97.35% | 106 מתוך 5,400 |
| UC Merced | דיוק | 88.10% | 84.52–90.96% | 45 מתוך 420 |
| AID | דיוק | 73.95% | 72.00–75.51% | 472 מתוך 2,000 |
| Burn Scars | mIoU | 81.53% | ריצה בודדת, ללא רווח סמך | 120 דוגמאות |

ב־AID היו 521 שגיאות, מתוכן 472 עם תשובה חסרה או מחוץ למילון. ב־UC Merced היו 45 מקרים כאלה מתוך 50 שגיאות. אי אפשר להפריד מהסיכום הזה בין הימנעות לבין חיזוי של משפחה אחרת. לכן Auto02 בודק את הניתוב לפני השקעה נוספת באימון מומחי RGB. אין להסיק מהנתונים על דירוג רשמי או לפרסם ציון מאוחד.

במקביל להרצה ניתן להכין את [Followup01](FOLLOWUP01_HE.md) על CPU נפרד. [תנאי השחרור](STABLE_HE.md) מחייבים בדיקה של חבילת ההפצה המדויקת בכל גרסה.

[הכנת המודל ב־CPU](https://colab.research.google.com/github/yehuda-rubin/OpenAerialAI/blob/main/notebooks/auto01_prepare.ipynb) · [הרצת המודל על קבוצות המבחן](https://colab.research.google.com/github/yehuda-rubin/OpenAerialAI/blob/main/notebooks/auto01_public_test.ipynb)

המחברת מריצה רק את `Auto.predict(images)` של [Auto01](AUTO01_HE.md). היא מקבלת את אותו קוד מודל בדיוק, עם כל המומחים, הראוטר הראשי והמדיניות הפנימית הקפואה. המודל אינו מקבל שם מאגר או משפחה. אין ערבוב בין המאגרים, אימון, חיפוש, בחירת מומחה מבחוץ או ציון משוקלל. אין צורך להריץ את auto01_queue או Smart RGB01.

| קבוצת מבחן | דוגמאות | מדידה |
|---|---:|---|
| [EuroSAT](https://huggingface.co/datasets/torchgeo/eurosat/tree/1ce6f1bfb56db63fd91b6ecc466ea67f2509774c) | 5,400 | Accuracy על חלוקת TorchGeo ובקלט JPEG של המודל |
| [UC Merced](https://huggingface.co/datasets/torchgeo/ucmerced/tree/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a) | 420 | Accuracy על חלוקת TorchGeo |
| [AID](https://huggingface.co/datasets/isaaccorley/aid/tree/e6767964e40f567a18eac6e6ca5fce397e4ce411) | 2,000 | Accuracy על חלוקת geo-eval-harness. למאגר המקורי אין חלוקה רשמית יחידה |
| [GEO-Bench-2 Burn Scars](https://huggingface.co/datasets/aialliance/burn_scars/tree/a31f44bd17e4889c33777576068a14461c9e436a) | 120 | mIoU על רשת המקור 512×512, אם הארכיון המקורי זמין |

הסיווג משתמש בתמונות המוכנות של המערכת ובחלוקות החיצוניות המאומתות. מתבצעת התאמה מדויקת של שם המחלקה לפלט המותר בכל מבחן אחרי החיזוי. הימנעות ושם שאינו ברשימה נספרים כשגיאה. הדיוק ורווח הסמך מחושבים על ידי bootstrap_accuracy של [geo-eval-harness](https://github.com/torchgeo/geo-eval-harness) בגרסה 0.5.0 עם 200 דגימות וזרע 0. המודל כבר הותאם לנתוני האימון. אין להשוות את התוצאה ישירות לטבלת linear probe שמחייבת מסווג חדש על ייצוג קפוא. RESISC45 הוחרג כי לא אומתה זהות המחיצות בין קובצי timm שעליהם הותאם המודל לבין TorchGeo.

בשריפות משתמשים בחלונות TerraTorch בגודל 224 ובצעד 192 וממזגים את מסכות ההחלטה המקודדות כ־one-hot. מדד TorchMetrics MulticlassJaccardIndex מחושב על שתי המחלקות עם החרגת 2. Auto01 תומך במשימה אחת בלבד עבור HLS עם שישה ערוצים. זה מבחן חיזוי של משקלים קבועים בזרע 137. [פרוטוקול הלוח](https://github.com/The-AI-Alliance/GEO-Bench-2-Leaderboard) כולל ניסויי התאמה וחזרות. אין כאן הגשה או דירוג רשמי.

## הרצה

1. אם כבר הופיעה ההודעה Auto01 CPU ready, דלגו על ההכנה. אחרת הפעילו את מחברת ה־CPU עם ה־Drive המקורי של Champions01 ו־Atlas. לאחר בדיקת המקורות סמנו `SOURCE_AND_WEIGHT_REVIEW = True` בשתי המחברות.
2. על L4 או A100 הפעילו רק את auto01_public_test עם Run all. הרצה ראשונה בונה את מאגר השכנים הקבוע מתמונות האימון אם אינו קיים. אין עדכון משקלים. אין להפעיל במקביל את auto01_queue שכותבת לאותה תיקיית נעילה.
3. ברירת המחדל 90 דקות עבודה. לעצירה לחצו Stop פעם אחת, המתינו ל־Paused ולסנכרון ונתקו ידנית. בהמשך השתמשו באותה גרסה. סיווג נשמר כל 256 תמונות ובסיום כל קבוצה. שריפות נשמרות אחרי כל תמונה.
4. הסיכום ב־`MyDrive/OpenAerialAI/adaptation-v1/auto-v1/runs/public-test01/summary.json`. אם קובץ ההכנה המקורי של GEO-Bench-2 חסר ב־`flagship-v1/data/geobenchv2/burn_scars/`, הסיווג יושלם ו־burn_complete יהיה false. לאחר שחזור הארכיון אפשר להריץ שוב רק את מחברת ה־GPU. הקבצים הפרטיים נשארים ב־Drive.
