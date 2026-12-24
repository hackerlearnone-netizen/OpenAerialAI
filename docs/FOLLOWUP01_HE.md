# Followup01 • בדיקות פרטיות של RESISC45 ושל EuroSAT MS

[הכנה ב־CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/followup01_prepare.ipynb) · [תור L4 או A100](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/followup01_queue.ipynb) · [תנאי כניסה למודל הראשי](STABLE_HE.md)

## סדר ההרצה

אם כבר הוכנו קבצים או שקיבלתם שגיאת plan.json, התחילו ב[בדיקת מצב ב־CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/auto01_status.ipynb). המחברת קוראת קבצים בלבד, בודקת את הנתיב שהוגדר ומחפשת תוכניות נוספות תחת OpenAerialAI ובעומק תיקייה אחת. היא אינה בודקת סשנים פעילים או את תוכן כל המשקלים. אין להתחיל שוב משימה שרצה כעת.

1. הכנת Followup01 ב־CPU עצמאית. אפשר להפעיל אותה לפני [Auto01](AUTO_PUBLIC_HE.md) או במקביל אליו. היא קוראת את Champions01 ואת dg-v1 ואינה יוצרת או משנה את תוכנית Auto01. אין צורך ב־Smart או באימון. בדקו את מקורות הדאטה והמשקלים, ובשתי המחברות הגדירו `SOURCE_AND_WEIGHT_REVIEW = True` אחרי הבדיקה. בחרו Run all.
2. ברירת המחדל `LANE = "both"` מריצה ms ואז resisc45. אפשר לבחור בנפרד `"ms"` או `"resisc45"` בשתי המחברות ולהריץ על משאבים נפרדים. אין להפעיל שני כותבים לאותו מסלול. לכל מסלול חפשו CPU verified. במסלול RESISC45 ההכנה מורידה שלושה קובצי Parquet מאומתים בסדר גודל של 0.43GB ל־Drive. במסלול MS נעשה שימוש חוזר בקובצי dg-v1.
3. לאחר סיום Public Test וסנכרון הקבצים מפעילים את התור על L4 או A100. נדרשים plan.json, locked.json ובנק הייחוס המקוריים ב־auto01. התור טוען את המשקלים השמורים ומוודא התאמה לסביבת Auto01. אם אין התאמה עצרו ובדקו את הלוג. אין למחוק את קובצי הנעילה או לערבב גרסאות.
4. ברירת המחדל 90 דקות עבודה לאחר התקנה. מגבלת הזמן נבדקת בין פעולות. לעצירה לחצו Stop פעם אחת, המתינו ל־Paused ולסנכרון ואז נתקו ידנית. ממשיכים באותה גרסה והגדרות. נשמרים בלוקים של 256 תמונות ובלוק אחרון חלקי. בלוק שלא הושלם יחושב מחדש.
5. הסיכומים ב־`MyDrive/OpenAerialAI/adaptation-v1/auto-v1/runs/followup01/ms/summary.json` וב־`.../followup01/resisc45/summary.json`. הלוגים ב־`adaptation-v1/logs/followup01/`. שתפו רק סיכומים מצרפיים. קובצי המשקלים, התחזיות, הנתונים והלוגים נשארים פרטיים.

אם מחברת ה־CPU מציגה Complete auto01_prepare on CPU first, פתחו מחדש את שתי מחברות Followup01 מהקישורים למעלה. בדקו שבשתיהן וב־Auto01 מוגדרים אותו חשבון ו־DRIVE_ROOT. ברירת המחדל היא `/content/drive/MyDrive/OpenAerialAI/adaptation-v1`. אם plan.json חסר בתור ה־GPU, בדקו סנכרון ותיקייה לפני הרצה חוזרת. רק אם טרם נוצרה תוכנית הריצו auto01_prepare ואחריה auto01_public_test. אין ליצור קובצי נעילה ידנית.

## מה נבדק

- RESISC45 משתמש ב־Auto01 הקפוא. ההכנה בודקת התאמה של 31,500 מזהים בין [timm](https://huggingface.co/datasets/timm/resisc45/tree/fe12fc5f1b7606543b0355eda392f1ddc54625c6) לבין [רשימות החלוקה](https://huggingface.co/datasets/isaaccorley/resisc45/tree/883edc0eee77b2c84225472f10f126e3ed83fa6e), כולל כפילויות, תוויות וסדר במטמון. שינוי חלוקה חוסם את המסלול. הבדיקה על 6,300 תמונות במטמון 224×224. זהות מזהים אינה מוכיחה זהות פיקסלים בין מקורות.
- EuroSAT MS בודק מועמד מחקרי מורחב שמוסיף ל־Auto01 זיהוי של קלט int16 בגודל 13×64×64 בסדר הערוצים של ארכיון EuroSAT_MS. הראוטר משתמש במדיניות MS13 הקיימת של Champions01 עם זרע 137. משווים בנפרד ל־MS6 שבוחר שישה ערוצים מאותו קלט. אין תמיכה כללית בכל חיישן בעל 13 ערוצים. קלט HLS של שריפות נשאר נפרד. בודקים את [רשימות EuroSAT](https://huggingface.co/datasets/torchgeo/eurosat/tree/1ce6f1bfb56db63fd91b6ecc466ea67f2509774c), גיבובי המטמון וסדר התוויות. שיוך מזהי ה־TIFF המקוריים נשען על שלב ההכנה של dg.spectral. המבחן כולל 5,400 דוגמאות.
- auto מקבל רק תמונות. family מקבל מראש את המשפחה ו־single מפעיל את מומחה הבסיס. ב־MS13 המסלול קבוע לפי צורת הקלט ולכן צפויה זהות עם family. הדוח מציג דיוק, רווח סמך, הימנעויות או פלט מחוץ למילון, התפלגות ניתוב ומספר הצלחות שנוספו ואבדו. התאמת שם מחלקה נעשית אחרי החיזוי. שם תקין יכול להתאים גם דרך משפחה אחרת. מדד הדיוק מחושב עם bootstrap_accuracy של [geo-eval-harness](https://github.com/torchgeo/geo-eval-harness) 0.5.0.
- אלו בדיקות מחקר על חלוקות ציבוריות. אין אימון, הגשה או דירוג רשמי. שני מסלולי המחקר משתמשים בגרסאות שונות. אי אפשר לחבר את התוצאות ולהציגן כציון מוצר. [לפני שחרור](STABLE_HE.md) בודקים שוב את אותה חבילה סופית בכל הפרוטוקולים הציבוריים המקוריים הנדרשים.
