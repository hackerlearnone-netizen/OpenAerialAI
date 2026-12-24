# OpenAerialAI Flagship · הבנצ׳מרקים ב־Colab

[Burn Scars בקאגל על TPU](BURN_TPU_HE.md) — בדיקה ללא אימון של Champions03 או חיפוש מקבילי חדש. מצב ההמשך של Colab נשאר נפרד.

**TorchGeo RGB01 הושלם עם 98.09%.** [תוצאות מלאות ומחברות ההמשך RGB02](FLAGSHIP_RGB02_HE.md). שמרו את תיקיית המקור. GEO-Bench-2 ממשיך במחברות המקוריות שלהלן.

המחברות מפעילות את המועמדים שלנו בלבד. ההשוואות קוראות ציונים מקובצי CSV פומביים שנעולים לגרסת המקור. הנתונים, המשקולות והתוצאות נשמרים ב־Google Drive הפרטי. לשני המסלולים השתמש באותן שתי מחברות ובאותו `DRIVE_ROOT`.

## מה להריץ

פתח את [מחברת ההכנה ב־Colab](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/flagship_prepare.ipynb) ואת [מחברת ה־GPU ב־Colab](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/flagship_queue.ipynb). אחרי סקירת המקורות שלהלן, הגדר `SOURCE_AND_WEIGHT_REVIEW = True` בכל הרצה.

**המשך אחרי תקלה** — המתן לסיום הכנה פעילה ולסנכרון. אל תמחק את `identity.json` או תוצאות קיימות. פתח מחדש את מחברת ה־GPU המעודכנת עם אותו מזהה, מסלול, נתיב וגרסת PyTorch. קובץ `torchgeo-eurosat-ready.json` לבדו אינו מאשר שהסתיימה הכנת UC Merced. המחברת בודקת גם את המניפסט, המחיצות, משקלי הבסיס וטבלת הייחוס. אם חסר קובץ, בדוק תחילה נתיב וסנכרון ורק אחר כך השלם את הכנת ה־CPU המתאימה. במקרה של אי־התאמת זהות שמור את כל הפלט ובדוק את הגרסאות לפני ניסיון נוסף.

לאחר החיבור ל־Drive ובדיקות הסביבה, כל ניסיון מקבל לוג חדש ב־`DRIVE_ROOT/logs/<TRACK>/`. שגיאות של תהליך ההערכה מודפסות בתא ונשמרות בלוג. במקרה של תקלה שמור את ה־traceback הראשון. אין כאן ניתוק אוטומטי או תקרת CU. `MINUTES` מגביל את עבודת התהליך לאחר התקנת התלויות. נתק ידנית רק את ה־runtime שסיים, לאחר סנכרון.

| שלב | מחברת ו־Runtime | ההגדרות |
| --- | --- | --- |
| 1 | `flagship_prepare.ipynb` על **CPU** | `TRACK = "torchgeo"` והפעל **Run all**. חכה ל־`Official benchmark preparation complete: torchgeo`. |
| 2 | `flagship_queue.ipynb` על **L4 או A100** | `TRACK = "torchgeo"`, `RUN_ID = "flagship-official01"` והפעל **Run all**. |
| 3 | `flagship_prepare.ipynb` על **CPU** | שנה רק ל־`TRACK = "geobench2"`, הפעל **Run all** וחכה ל־`Official benchmark preparation complete: geobench2`. |
| 4 | `flagship_queue.ipynb` על **A100 מומלץ, L4 נתמך** | `TRACK = "geobench2"`, אותו `RUN_ID` והפעל **Run all**. |

השאר את `DRIVE_ROOT = "/content/drive/MyDrive/OpenAerialAI/flagship-v1"` ואת `MINUTES = 75` ב־GPU להתחלה. GEO-Bench-2 כולל 16 ניסויי ולידציה וחמש ריצות מבחן, ויכול להימשך מספר חיבורי GPU. כדאי להקצות לפחות 25 GB ב־Drive להרצת שני המסלולים. המחברות מבקשות אישור גישה ל־Drive ומשתמשות ב־PyTorch של ה־runtime. בסיום נתק את ה־runtime דרך Colab.

## מה בדיוק נמדד

- **TorchGeo.** מאמנים את מתאמי ה־RGB של OpenAerialAI על מחיצות האימון והוולידציה של UC Merced על גבי DINOv2 Large. לאחר מכן מקפיאים את המקודד ומפעילים את `geo-eval-harness` ‏0.5.0 עם הפרוטוקול הרשמי של EuroSAT RGB ‏`linear`. משתמשים בערוצי RGB, נרמול לפי הדאטה, תמונות 224, חלוקה 16,200/5,400/5,400, חיפוש C על ולידציה והתאמה סופית על אימון וולידציה לפי הגדרות הרתמה. התוצאה משקפת את הייצוג הקפוא עם הפרוב של TorchGeo. הקוד משווה רק לשורות שמשתמשות באותה חלוקה, שיטת ניקוד, נרמול והגדרות פרוב. [TorchGeo · הערכת מודל משלנו](https://torchgeo.org/geo-eval-harness/user/eval_own_model.html) · [מקורות UC Merced](https://huggingface.co/datasets/torchgeo/ucmerced/tree/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a) · [DINOv2 Large](https://huggingface.co/facebook/dinov2-large)
- **GEO-Bench-2.** מאמנים את מועמד השריפות שלנו עם מקודד Prithvi 300M וראש סגמנטציה של OpenAerialAI על Burn Scars הרשמי. משתמשים ב־DataModule של הבנצ׳מרק, בחלוקה 524/160/120, בנרמול לפי פס, בחיתוכי 224 באימון ובאינפרנס באמצעות חלונות על מלוא תמונת הוולידציה והמבחן. ‏TerraTorch מחשב Multiclass Jaccard Index ‏(mIoU) תוך התעלמות מתווית `2`. לפני מבחן מריצים 16 ניסויי ולידציה, בתחום קצבי הלמידה והאצוות של המאמר. ההגדרות שנבחרו על ולידציה ננעלות ומאומנות מחדש בחמישה זרעים. הבחירות שלנו כוללות ראש ליניארי, חיפוש אקראי קבוע מראש ואצווה אפקטיבית באמצעות צבירת גרדיאנטים. הן מתועדות בדוח ומובחנות ממתכון ה־UNet של הגשת הייחוס. [פרוטוקול ונספח ההרצה](https://arxiv.org/html/2511.15658#S3) · [קובץ Burn Scars הרשמי](https://huggingface.co/datasets/aialliance/burn_scars/tree/a31f44bd17e4889c33777576068a14461c9e436a) · [Prithvi 300M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M)

תוצאות הייחוס כוללות GeoRSCLIP ו־DOFA ב־EuroSAT RGB, וכן Clay, SSL4EO ו־Prithvi TL ב־Burn Scars. הדוח מציג את הציון, הפער בנקודות אחוז והמקור לכל תוצאה שפורסמה. אלה השוואות מקומיות על שני פאנלים. דירוג רשמי מתקבל דרך הלוח של כל מסלול, וכאן לא מתבצעת הגשה אוטומטית. [טבלאות TorchGeo](https://github.com/torchgeo/geo-eval-harness/tree/8eba26a478df90a393275782ea2ceb78ea3479e2/results/models) · [לוח GEO-Bench-2 וכללי ההגשה](https://github.com/The-AI-Alliance/GEO-Bench-2-Leaderboard)

## פלט והמשך אחרי עצירה

```text
MyDrive/OpenAerialAI/flagship-v1/runs/flagship-official01/
  torchgeo/official-summary.json
  torchgeo/torchgeo-results.csv
  geobench2/official-summary.json
  geobench2/selection.json
  geobench2/seed-*/best.ckpt
```

בסיום מופיעה ההודעה `Official comparison complete` עם הנתיב לדוח. אם נגמר החלון, פתח שוב את מחברת ה־GPU עם אותו `TRACK`, אותו `RUN_ID` ואותה גרסת PyTorch. התור משתמש בעבודות שכבר הושלמו ובקובצי האימון שנשמרו. ב־TorchGeo, פרוב שלא הספיק לכתוב שורת תוצאה עשוי להתחיל מחדש. ב־GEO-Bench-2, חלק מהאפוק האחרון עשוי לחזור. שמור על הרצה אחת בכל מסלול ומזהה. הפרסום של משקולות או תוצאות נשאר לפי [נוהל הפרסום של הפרויקט](DATA_GOVERNANCE.md#publication).

ליצירה מחדש של שתי המחברות מהמאגר, הרץ `python tools/build_flagship.py`.
