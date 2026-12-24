# המשך Colab אחרי Transfer

[תוצאות Transfer](ROUND_TRANSFER_HE.md) · [פרוטוקול ותנאי מקורות](COLAB_NEXT.md) · [מצב הפרויקט](STATUS_HE.md)

כל הנתיבים יחסיים ל־`MyDrive/OpenAerialAI/`. המחברות מקושרות לגרסה קבועה הכוללת את תיקון שמירת ResNet. פתח כל מחברת מחדש, בדוק את ההגדרות בתא הראשון והפעל Run all. לאחר בדיקת תנאי השימוש הגדר `REVIEWED = True`. אין צורך לשנות את קוד התא השני.

## לפני שמקצים GPU

| מסלול | תיקייה | הכנה הושלמה | מסלול הושלם |
|---|---|---|---|
| Foundation | `colab-next-v1/visarena-foundation/` | `ready.json` | `runs/summary.json` |
| Fusion02 | `colab-next-v1/visarena-fusion/` | `ready.json` | `runs/summary.json` |
| Router V19 | `sensors-next/sensors7375-v1/73-74-75/` | `data/ready.json` עם משימות 73–75 | `runs/summary.json` עם התוצאות של 73, 74 ו־75 |

- אם כבר קיים סיכום מלא, דלג על המסלול ושמור את כל הפלט. בהרצות נפרדות אין צורך בסיכום המשולב של detection.
- אם יש הכנה תואמת וסנכרון הושלם, עבור ישירות ל־GPU. אל תדרוס הכנה קיימת עם אימון חלקי. אם חסר קובץ הכנה לצד `runs/identity.json`, בדוק נתיב וסנכרון ושחזר את ההכנה המקורית לפני שינוי גרסה.
- בהיעדר הכנה ועבודה חלקית, הפעל CPU תחילה עם Accelerator = None. השאר את ערך התעריף המקורי ב־CPU. עבור ל־GPU רק אחרי הודעת המוכנות וסיום הסנכרון.
- בחר L4 או A100. בכל תור GPU הגדר `MINUTES = 90` וכתוב ב־`CU_PER_HOUR` את המספר העדכני מ־Resources. שלושת התורים חולקים תקציב מוערך של 60 CU כולל שימוש קודם ב־`sensors-next/budget.json`. הפעל תור GPU אחד בכל פעם. אל תמחק את קובץ התקציב.

## 1. Foundation

[תור GPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/b1e98c3c348211e2b491af87dfd044c9eb586c78/notebooks/colab_next_queue.ipynb) · [הכנת CPU במקרה הצורך](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/b1e98c3c348211e2b491af87dfd044c9eb586c78/notebooks/colab_next_prepare.ipynb)

בשתי המחברות בחר רק `PLAN = "foundation"`. גם אם בפעם הקודמת בחרת detection, שלב Foundation נשמר באותה תיקייה. ההרצה הישירה עוקפת את Transfer. השורה `queue foundation` מאשרת את הבחירה. השאר את תוצאות Transfer ב־Drive.

ההכנה מסתמכת על VisArena ועל מאגר KIOS יחיד תחת `sensors-next/renew-v1/*/data`. המתן ל־`Ready foundation` אם נדרשה הכנה. השאר את גרסאות torch ו־torchvision ואת קובצי ההכנה כפי שהיו. קובצי `fit.json`, משקלים תקינים ומקטעי חיזוי שהושלמו מאפשרים דילוג. אימון שנקטע ממשיך מ־`resume.pt` תקין. אם השמירה הראשונה נכשלה, אותו אימון עשוי להתחיל מהתחלה. הופעת `Starting mobile` לבדה אינה מעידה על אימון מחדש. שמור את שני המודלים, האפוקים ו־`runs/weights.json` פרטיים.

## 2. Fusion02

[הכנת CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/b1e98c3c348211e2b491af87dfd044c9eb586c78/notebooks/colab_next_prepare.ipynb) · [תור GPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/b1e98c3c348211e2b491af87dfd044c9eb586c78/notebooks/colab_next_queue.ipynb)

באותן מחברות החלף בתא הראשון של כל מחברת את ההגדרה ל־`PLAN = "fusion"`. המתן ל־`Ready fusion` אם הכנת כעת. השאר את תיקיות `adaptation-v1/fsp-v1/data` ו־`adaptation-v1/fsp-v1/runs/fsp/fusion` כולל הסיכום והמשקלים המקוריים. השלב משתמש במודלים קיימים ובוחר מדיניות להיעדר חיישן. אין צורך לאמן שוב את FSP.

## 3. Router V19

[הכנת CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/b1e98c3c348211e2b491af87dfd044c9eb586c78/notebooks/sensors73_75_prepare.ipynb) · [תור GPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/b1e98c3c348211e2b491af87dfd044c9eb586c78/notebooks/sensors73_75_queue.ipynb)

השאר `TASKS = [73, 74, 75]` באותו סדר בשתי המחברות. שמור את נתוני V17 ואת הפלט המקורי של Sensors63–70 ב־Drive. ההכנה משתמשת בבדיקות של V18 ועשויה להדפיס תחילה הודעת V18. המתן ל־`Ready for V19`. אין צורך להריץ את V18 מחדש. שלב 73 מחפש שלישיות, 74 מאמת ובוחר ו־75 בודק את הבחירה על 13 פאנלים. `runs/router-v19.json` לבדו מציין בחירה, לא את השלמת שלב 75.

## עצירה והמשך

לעצירה לחץ Interrupt פעם אחת והמתן לשמירה, לסנכרון ולניתוק. להמשך השתמש באותו Drive, באותה מחברת GPU ובהגדרות המסלול והספריות המקוריות. עדכן את התעריף הנוכחי. ייתכנו אימותים חוזרים או חזרה על מקטע חלקי. אם מתקבלת `Changed inputs` או שגיאת גרסה, עצור ובדוק את זהות ההרצה במקום למחוק את התיקייה. לסקירה הורד רק את הסיכומים ושנה את שמות העותקים המקומיים ל־`foundation-summary.json`, `fusion02-summary.json` ו־`router-v19-summary.json`. אל תשנה שמות ב־Drive.
