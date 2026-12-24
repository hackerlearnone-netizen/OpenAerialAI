# OpenAerialAI מול תוצאות הבנצ׳מרק בעולם

[RESISC45 בבדיקת Followup01](FOLLOWUP01_HE.md) · Auto01 השיג 58.76% דיוק מקצה לקצה על 6,300 דוגמאות. עם משפחה ידועה מראש התקבלו 96.56% למשפחה ו־96.14% למומחה יחיד. אלו בקרות אבחון. אין דירוג עולמי מאומת.

[Auto01 עם ניתוב מלא](AUTO_PUBLIC_HE.md) השיג דיוק 96.87% ב־EuroSAT RGB, ‏88.10% ב־UC Merced ו־73.95% ב־AID. ב־Burn Scars נמדד 81.53% mIoU. אלו מדידות ישירות בחלוקות ציבוריות עם משקלים מותאמים. אי אפשר להסיק מהן מקום בטבלת השוואה של מקודדים קפואים או של אימון חוזר.

[תנאי ההשוואה והקבלה ל־Stable](STABLE_HE.md) · [Followup01](FOLLOWUP01_HE.md) ממתין לתוצאות. לפני שחרור כל גרסה נדרש מבחן חוזר לחבילה הסופית על הבנצ׳מרקים הציבוריים המקוריים. אין עדיין דירוג מאומת למודל המלא.

בדיקת מקורות ל־23 בדצמבר 2026. הדוח מכסה את משפחות ההערכה שלהן נמצאה תוצאה במאגר ובתיקיית `artifacts` המקומית. התוצאות מוצגות באחוזים, למעט יחידות שמצוינות במפורש. ציון שלנו הוא תוצאת מבחן מתועדת. אם הוא שייך למודל שנבחר מראש על סט הולידציה, הדבר מצוין בשורות שבהן יש גם ציון גבוה יותר שנצפה במבחן.

**איך לקרוא את הדירוגים.** מקום 1–3 פירושו שלוש התוצאות המובילות שניתן לאמת בתוך המקור והפרוטוקול המצוינים. פרוטוקול תואם דורש אותה גרסת דאטה, חלוקת מבחן, הגדרת משימה ומדד. עמודת ההשוואה מציינת הבדלים בקלט, בחלוקה, בהגדרת המדד או בחישוב הממוצע. קוד פתוח כאן פירושו מימוש פומבי ברישיון פתוח. זמינות משקולות למודל הספציפי נבדקת בנפרד מזמינות הקוד. קוד סגור דורש זיהוי חיובי של שירות או מודל קנייני, או הגשה שחומר המימוש הספציפי שלה אינו זמין לציבור. תוצאה מחקרית עם סטטוס לא ברור נשארת אסמכתא בלבד.

## 1. קוד פתוח

| בנצ׳מרק ומדד | מקום 1 | מקום 2 | מקום 3 | התאמה לניסוי שלנו ומקור |
| --- | --- | --- | --- | --- |
| AID RGB · Accuracy, linear probe | GeoRSCLIP ViT-H/14 **98.80%** | GeoRSCLIP ViT-L/14 **98.80%** | SkyCLIP ViT-L/14 **98.40%** | geo-eval-harness, תיקו בראש. גדלים 6,000/2,000/2,000 כמו אצלנו. הלוח מתעד חלוקה שכבתית משלו. אצלנו הרשימות נלקחות מגרסה נעולה של AID. זהות החברות במבחן טרם אומתה. [CSV של המדידות](https://github.com/torchgeo/geo-eval-harness/tree/main/results/models) · [GeoRSCLIP](https://github.com/om-ai-lab/RS5M) · [SkyCLIP](https://github.com/wangzhecheng/SkyScript) |
| UC Merced RGB · Accuracy, linear probe | SkyCLIP ViT-L/14 **99.52%** | DOFA ViT-L ו־GeoRSCLIP ViT-H/14 ו־ViT-L/14 **99.29%** | תיקו במקום 2 | geo-eval-harness, ‏420 תמונות מבחן. גם RemoteCLIP ViT-B/32 ו־ViT-L/14 קיבלו 99.29%, עם חשיפת קדם־אימון ל־UC Merced שתועדה במחקר אחר. [CSV של המדידות](https://github.com/torchgeo/geo-eval-harness/tree/main/results/models) · [חשיפת קדם־אימון](https://arxiv.org/html/2611.13849#S5) |
| NWPU-RESISC45 RGB · Accuracy, linear probe | GeoRSCLIP ViT-L/14 **97.05%** | GeoRSCLIP ViT-H/14 **96.79%** | SkyCLIP ViT-L/14 **95.94%** | geo-eval-harness, ‏6,300 תמונות מבחן. פרוטוקול linear probe מול התאמת OpenAerialAI. [CSV של המדידות](https://github.com/torchgeo/geo-eval-harness/tree/main/results/models) |
| EuroSAT RGB · Accuracy, linear probe | GeoRSCLIP ViT-H/14 **98.59%** | DOFA ViT-L **98.50%** | GeoRSCLIP ViT-L/14 **98.48%** | Flagship RGB01 **98.09%**. מקום 8/104 בחישוב מקומי, 27 תשובות נכונות מאחורי המוביל. נרמול bandspec_zscore. [מקור](https://github.com/torchgeo/geo-eval-harness/tree/8eba26a478df90a393275782ea2ceb78ea3479e2/results/models) · [כל הדירוג](../results/flagship_rgb_comparison.csv) |
| EuroSATSpatial RGB · Accuracy, linear probe | GeoRSCLIP ViT-L/14 **97.06%** | GeoRSCLIP ViT-H/14 **96.83%** | DOFA ViT-L **96.52%** | geo-eval-harness, ‏5,400 תמונות מבחן מול 900 בתת־המדגם המקומי. [CSV של המדידות](https://github.com/torchgeo/geo-eval-harness/tree/main/results/models) |
| EuroSAT-SAR · Accuracy, linear probe | SoftCon DINOv2 ViT-B/14 **91.11%** | SoftCon DINOv2 ViT-S/14 **90.72%** | CROMA Base S1 **89.67%** | geo-eval-harness, ‏5,400 תמונות. Sensors01–04 שומרים את חלוקת המקור בגרסה המקומית עם 2,703 מבחן. [CSV של המדידות](https://github.com/torchgeo/geo-eval-harness/tree/main/results/models) · [SoftCon](https://github.com/zhu-xlab/softcon) |
| EuroSAT-SAR מרחבי · Accuracy, linear probe | SoftCon DINOv2 ViT-B/14 **87.09%** | SoftCon DINOv2 ViT-S/14 **86.24%** | CROMA Large S1 **84.89%** | geo-eval-harness, ‏5,400 תמונות. אצלנו Sensors07/12 ממפים בחלוקה מרחבית לפי שמות קובץ ומסירים קלטים כפולים. [CSV של המדידות](https://github.com/torchgeo/geo-eval-harness/tree/main/results/models) |
| EuroSAT-SAR · Overall Accuracy לאחר התאמה | FG-MAE SAR **85.9%** | MAE **81.0%** | baseline supervised **78.4%** | דירוג נפרד בתוך המאמר המקורי, טבלה VIII. [המאמר](https://elib.dlr.de/202303/1/2310.18653v1.pdf#page=11) · [מימוש](https://github.com/zhu-xlab/FGMAE) |
| BreizhCrops FRH04 · Overall Accuracy, L2A | Transformer **80%** | LSTM **80%** | TempCNN ו־StarRNN **79%** | תוצאות מעוגלות במאמר המקורי, כולל תיקו. המאמר מאמן ב־3 אזורים ובוחר 45 תצפיות. אצלנו פילטר דגימות, מספר תצפיות ומחלקות משתנים בין הריצות. [טבלה 2](https://arxiv.org/html/1905.11893) · [קוד](https://github.com/dl4sits/BreizhCrops) |
| Crop UCR · Accuracy | InceptionTime **79.85%** | DrCIF **77.99%** | MultiROCKET **77.96%** | שלוש התוצאות המובילות מתוך Bake Off Redux 2023. פולד 0 הוא חלוקת UCR המקורית. זהו מבחן ההשוואה הקרוב ביותר ל־Crop הרגיל שלנו. Unique Crop משתמש בסינון נוסף. [קובצי הציונים](https://timeseriesclassification.com/results/PublishedResults/Bakeoff2023/) · [המחקר](https://arxiv.org/abs/2304.13029) · [מימושי aeon](https://github.com/aeon-toolkit/aeon) |
| BigEarthNet v2 · Multilabel F1, GEO-Bench-2 | TerraMind Large **76.46%** | TerraMind Base **75.61%** | Prithvi-EO-2.0 600M TL **75.05%** | שלושה מודלים שונים. ממוצע 5 זרעים מהגשות `2ce4a907` ו־`114be1f0`, התאמה מלאה ו־100% תוויות. Large מההגשה שבוחרת לכל מודל בין S2 למיזוג S1+S2. המדד הפומבי הוא F1, אצלנו התוצאה הראשית היא macro AP מ־RGB. [נתוני הלוח](https://huggingface.co/spaces/aialliance/GEO-Bench-2-Leaderboard/tree/main/results) · [TerraMind](https://github.com/IBM/terramind) · [Prithvi](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-600M-TL) |
| HLS Burn Scars · mIoU, GEO-Bench-2 | Clay v1 ViT-B **89.32%** | SSL4EO-S12 DINO ResNet-50 **89.25%** | DOFA ViT-L **89.19%** | ממוצע 5 זרעים מהגשת `114be1f0`, התאמה מלאה ו־100% תוויות. אצלנו Smart02 קורא את קובץ Burn Scars של GEO-Bench-2 מגרסה נעולה ומשתמש בראש סגמנטציה ליניארי. הגרסה והעיבוד המדויקים בהגשות דורשים אימות לפני חישוב פער ביצועים. [נתוני הלוח](https://huggingface.co/spaces/aialliance/GEO-Bench-2-Leaderboard/tree/main/results) · [Clay](https://github.com/Clay-foundation/model) · [SSL4EO-S12](https://github.com/zhu-xlab/SSL4EO-S12) · [DOFA](https://github.com/zhu-xlab/DOFA) · [פרוטוקול Arena](ARENA.md) |
| Sen1Floods11 · Water IoU, PANGAEA | U-Net **85.05%** | CROMA **84.15%** | Prithvi **83.26%** | טבלה A6 עם 100% תוויות. לפי mIoU הסדר זהה והציונים **91.42%**, **90.89%**, **90.37%**. Vision3b משתמש ב־VV/VH וארבעה פסים אופטיים ובמסכת תקפות משלו, ו־Sensors21 משתמש ברדאר ברזולוציה מוקטנת. [טבלה A6](https://arxiv.org/html/2412.04204v2#A1.SS4) · [קוד הערכה](https://github.com/VMarsocci/pangaea-bench) · [CROMA](https://github.com/antofuller/CROMA) |
| LEVIR-CD · F1 לשינוי, UCD 256 | BIT **88.84%** | DMINet **84.31%** | ChangeFormer **82.32%** | שלושת המובילים בתוך טבלת LEVIRCD256 של UCD. המקור מסמן `mF1` והציונים תואמים לממוצע ההרמוני של ה־precision וה־recall בטבלה. Vision3b עושה resize ל־512 ומשתמש בחלוקה ובטיפול מסכות משלו. [תוצאות ומימושים](https://github.com/AI4RS/UCD#levircd256) |
| HIT-UAV · mAP50, מאמר המאגר | SSD-512 **85.6%** | YOLOv4 **84.75%** | Faster R-CNN **76.8%** | דירוג ארבעת המודלים במבחן HIT-UAV במאמר. המשפחות זמינות בקוד פתוח. המאמר והניסוי שלנו משתמשים באותן ארבע מחלקות ומבחן המאגר. מימוש ההערכה וטיפול ה־DontCare עשויים להשפיע על ההשוואה. [המאמר](https://arxiv.org/html/2204.03245) · [SSD](https://github.com/weiliu89/caffe/tree/ssd) · [YOLOv4](https://github.com/AlexeyAB/darknet) · [Faster R-CNN](https://github.com/pytorch/vision) |
| LLVIP IR · pedestrian AP50, מאמר המאגר | YOLOv5l **96.5%** | YOLOv3 **94.0%** | — | שני המודלים שנמדדו בטבלה 3. שניהם הותאמו לדאטה היעד. Vision59 בודק העברה של גלאים שאומנו על דאטה אחר. [מאמר המאגר](https://arxiv.org/html/2108.10831#S5.SS2) · [מימושים](https://github.com/bupt-ai-cz/LLVIP#pedestrian-detection) |

### תוצאות ותשתיות השוואה נוספות

- **שיטת הסיכום ל־geo-eval-harness.** דירוג Accuracy על שורות `linear` ו־`partition=default`, עם התוצאה הגבוהה לכל וריאנט בקלט המצוין. התוצאות עשויות להשתמש בנרמולים שונים ובאיחוד סט הולידציה לאימון הסופי. לוח זה מרכז השוואות פומביות קרובות לפרוטוקולים שלנו. התוצאות המקומיות והמובילות החיצוניות אינן בהכרח על אותם מזהים ובאותה שיטת התאמה. [מימוש ופרוטוקול](https://github.com/torchgeo/geo-eval-harness) · [גרסאות הדאטה](https://torchgeo.org/geo-eval-harness/user/datasets.html)
- **VisDrone DET.** ל־test-dev יש תוצאות פומביות, כולל UAV-DETR-R50 עם **31.5% AP50:95** ו־**51.1% AP50** בארכיון שנבדק. הדירוג שם ממוין לפי AP50 כברירת מחדל. תוצאות תחרות `test-challenge` ותוצאות `val` שייכות לסטים אחרים. לא אומתה שלישייה מלאה לפי קוד פתוח/סגור עם אותו פרוטוקול הערכה מקומי. [הארכיון](https://www.sota2.com/research/sota/object-detection-on-visdrone-det-2019-test-dev) · [פרוטוקול VisDrone](https://aiskyeye.com/object-detection_2024/)
- **EuroSAT רב־ספקטרלי.** במצב `all` של geo-eval-harness, ‏TerraMind Large ו־Base השיגו **98.96%** ו־**98.91%**. OlmoEarth v1 Large ו־Base השיגו **99.11%** כל אחד. ב־EuroSATSpatial `all`, ‏OlmoEarth v1 Large, ‏v1.2 Base ו־v1 Base השיגו **98.26%**, **98.00%** ו־**97.96%**. לקוד OlmoEarth יש רישיון עם מגבלות שימוש, ולכן הציונים מופיעים כאן כאסמכתא. במצב `all` הערוצים הזמינים תלויים במודל. לא אותרה שלישייה עם אותה בחירת 6 פסים או 13 פסים והפיצולים המקומיים. [CSV של המדידות](https://github.com/torchgeo/geo-eval-harness/tree/main/results/models) · [רישיון OlmoEarth](https://github.com/allenai/olmoearth_pretrain/blob/main/LICENSE) · [פרוטוקול Arena](ARENA.md) · [גרסאות הדאטה החיצוניות](https://torchgeo.org/geo-eval-harness/user/datasets.html)
- **LandCover.ai v1.** נקודת הייחוס מהמאמר המקורי היא **85.56% mIoU**. בארכיון מופיעה תוצאת ConvFormer-M36 U-Net של **87.64%**. לא אומתו רישיון ומימוש להגשות המדויקות או שלישייה מלאה. [המאמר](https://arxiv.org/abs/2005.02264) · [הארכיון](https://codewithpapers.app/sota/semantic-segmentation-on-landcover-ai)
- **קוד זמין ברישיון ייעודי.** DINOv3 ViT-L הגיע ל־**95.9%** ב־EuroSAT, **95.2%** ב־UC Merced ו־**92.1%** ב־RESISC45 באותה טבלת linear probe. ב־BigEarthNet v2 ה־DINOv3 ConvNeXt-L קיבל **75.48% F1**. RSP מדווח על ViTAEv2-S עם **99.90%** ב־UC Merced ‏(80/20), ‏**96.91%** ב־AID ‏(20/80) ו־**95.60%** ב־RESISC45 ‏(20/80). [מחקר linear probe](https://arxiv.org/html/2611.13849#S5) · [רישיון DINOv3](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) · [תוצאות RSP](https://github.com/ViTAE-Transformer/RSP/tree/main/Scene%20Recognition#results-and-models) · [רישיון RSP](https://github.com/ViTAE-Transformer/RSP/blob/main/LICENSE)
- **VeRi-776.** נקודת ייחוס עם קוד היא TransReID עם **82.3% mAP** ו־**97.1% Rank-1**. ה־gallery המקומי מוגבל לתשע תמונות לכל רכב ו־200 שאילתות. התוצאות עם re-ranking או תמונות אימון נוספות דורשות עמודות נפרדות. [TransReID](https://github.com/damo-cv/TransReID) · [פרוטוקול Vision59](VISION59.md)
- **HIT-UAV, LLVIP ו־FLIR.** אלו מקורות פומביים עם ניסויי גילוי. HIT-UAV המקומי משתמש בארבע מחלקות ובטיפול מפורש ב־DontCare. LLVIP ו־FLIR מקומיים מודדים העברה לדאטה חיצוני. טבלאות של מודלים שאומנו באותו דאטה יעד, כולל תוצאות RGB+IR, אינן מתאימות להשוואת ההעברה. [HIT-UAV](https://doi.org/10.1038/s41597-023-02066-6) · [LLVIP](https://github.com/bupt-ai-cz/LLVIP) · [Sensors09](KAGGLE_RESULTS_VISION4_SENSORS09.md)
- **Crop UCR, Salinas, Songdo, UAVDT ו־pNEUMA.** יש מדידות חיצוניות על מערכי המקור. לפני שיוך מקום עולמי יש להתאים את המדיד למבחן המדויק. ב־Crop יש אצלנו מבחן מלא לצד סינון כפילויות, ב־Salinas חלוקת בלוקים והסרת וקטורים זהים בין הספליטים, ב־Songdo דגימת פריימים, ובמעקב שינוי גלאי, קליפים או כלל התאמה. [Crop UCR](https://www.timeseriesclassification.com/description.php?Dataset=Crop) · [Salinas](https://github.com/gokriznastic/HybridSN) · [Songdo](https://huggingface.co/datasets/rfonod/songdo-vision) · [UAVDT](https://sites.google.com/site/daviddo0323/projects/uavdt) · [pNEUMA Vision](https://zenodo.org/records/7426506)
- **פרוטוקולים מקומיים.** לא נמצאה שלישייה פומבית עבור PanBench כסיווג אריחים, 3DEP לפי נקודה מרכזית, Pavia ו־GENLIB בחלוקות המקומיות, TUFSeg לפי הטיסות שנדגמו, ESA WorldCover באיחודי האריחים שלנו, Krkonoše לפי נקודת LOW או טווח החזרים, Landsat באירועים שהוחזקו למבחן, KIOS לפי גובה הטיסה או UEIKAP לפי הפיצול שתוקן. גם מדדי זמן, כיול, עלות וכיסוי של הראוטרים תלויים בסט ובהגדרות הריצה. [Sensors03](SENSORS34.md) · [Sensors18–22](SENSORS1822.md) · [Sensors28–36](SENSORS28_36_RESULTS.md) · [Sensors46–54](SENSORS46_54_RESULTS.md) · [Renew](RETRAIN.md) · [Renew2](RETRAIN2.md)

## 2. קוד סגור ותוצאות עם מימוש ספציפי שאינו פומבי

| בנצ׳מרק ומדד | מקום 1 | מקום 2 | מקום 3 | התאמה לניסוי שלנו ומקור |
| --- | --- | --- | --- | --- |
| HIT-UAV · mAP50 על מדגם UL37 | Gemini 4 Neon **77.9%** | Gemini 4 Carbon **64.0%** | Gemini 4 Argon **55.2%** | שלושת ציוני הקוד הסגור הגבוהים מבין המודלים שמפורטים בדוח הזה. הדוח מאשר במפורש מקומות 1–2 בין 55 המודלים. 10 תמונות מול 579 אצלנו. [Ultralytics, עדכון 2 בדצמבר](https://www.ultralytics.com/blog/thermal-image-annotation#gemini-4-neon-leads-hit-uav-and-gemini-4-argon-leads-llvip) |
| LLVIP · mAP50 על מדגם UL37 | Gemini 4 Argon **91.5%** | Gemini 4 Carbon, Gemini 4 Neon ו־GPT‑6.1 Terra **88.3%** | תיקו במקום 2 | דירוג ארבעת המודלים הסגורים שהדוח מפרט. 10 תמונות מול 600 במבחן ההעברה שלנו. [Ultralytics](https://www.ultralytics.com/blog/thermal-image-annotation) |
| BigEarthNet v2 · Multilabel F1, GEO-Bench-2 | MS-ConvNeXt-XL Satlyst **75.911%** | MS-ConvNeXt-L Satlyst **75.909%** | — | הגשות מסמנות Apache-2.0 אך שדה מאגר הקוד הוא `N/A`. הווריאנטים נכללים כאן לפי זמינות המימוש בפועל, בלי לייחס להם רישיון קנייני. ממוצע 5 זרעים בכל הגשה. [הגשת XL](https://huggingface.co/spaces/aialliance/GEO-Bench-2-Leaderboard/tree/main/results/cc6f0fce-5665-4a71-a29b-ee6a5307095a) · [הגשת L](https://huggingface.co/spaces/aialliance/GEO-Bench-2-Leaderboard/tree/main/results/8e9ad785-8eac-4968-b5b2-dbe3e8067d93) |
| HLS Burn Scars · mIoU, GEO-Bench-2 | MS-ConvNeXt-XL Satlyst **90.12%** | — | — | ציון עבור ההגשה שלעיל, ממוצע 5 זרעים. גרסת L הוגשה רק לקבוצת הסיווג. [הגשת XL](https://huggingface.co/spaces/aialliance/GEO-Bench-2-Leaderboard/tree/main/results/cc6f0fce-5665-4a71-a29b-ee6a5307095a) |
| יתר מבחני OpenAerialAI בסעיף 3 | — | — | — | לא נמצאו ציוני מבחן בני השוואה ממודלים סגורים שניתן לאמת. GEO-Bench-2 אף מציין שהוא רשאי לדחות מודלים סגורים שאינם ניתנים לשחזור. סקירת AlphaEarth ו־VLEO-Bench לא סיפקה טבלת תוצאות באותו פרוטוקול מקומי. [GEO-Bench-2](https://arxiv.org/html/2511.15658#S3.SS8) · [AlphaEarth](https://arxiv.org/abs/2507.22291) · [VLEO-Bench](https://vleo.danielz.ch/) |

## 3. מפת המדדים שנמדדו אצלנו

הטבלאות מתעדות את המדד הראשי ואת המדדים המשניים המרכזיים. בדוחות ובסיכומי הריצה המקושרים יש פירוט לפי מחלקה, פרוטוקול וזרע. קישורים ל־`artifacts` מתייחסים לסיכומים מקומיים. הם זמינים בסביבת העבודה שבה נבדק הדוח.

בדיקת שימור מלאה מול אריחים ב־VisArena בסף 0.30 הראתה תוספת נטו של 952–1,204 התאמות לרכבים קטנים בשלושת מודלי YOLO לצד 3,431–3,689 זיהויי שווא נוספים בכל הגדלים. ב־Songdo אבדו נטו 2,197 ונוספו 23,086 זיהויי שווא. [כל שש ההשוואות](ROUND_VISARENA_3641_HE.md) · [המשך מול משקלי COCO](COLAB_NEXT.md)

### Transfer · גלאי COCO על VisDrone, ‏24 בדצמבר 2026

[דוח ושימור זיהויים](ROUND_TRANSFER_HE.md) · [מדדים מצטברים](../results/colab_transfer_summary.json) · [המשך ל־Foundation](COLAB_RESUME_HE.md)

כל שורה נמדדה על אותן 1,610 תמונות. הציונים באחוזים. כל זוג ערכים מציג תמונה מלאה ואז אריחים.

| Faster R-CNN | אנשים ומכוניות AP50 | אנשים ומכוניות AP לקטנים | כלי רכב AP50 | כלי רכב AP לקטנים |
|---|---:|---:|---:|---:|
| MobileNet V3 Large FPN | 10.60 / 18.87 | 0.92 / 3.54 | 6.73 / 11.39 | 0.30 / 1.66 |
| ResNet50 FPN | 22.43 / 29.64 | 5.84 / 9.23 | 11.78 / 14.94 | 2.36 / 3.74 |

ResNet50 עם אריחים הוביל בשני הפאנלים מבין התצורות שנבדקו כאן. בבדיקת השימור מול תמונה מלאה נוספו נטו 4,176 התאמות קטנות בפאנל אנשים ומכוניות ו־1,996 בכלי רכב. במקביל נוספו 8,117 ו־6,757 זיהויי שווא בכל הגדלים בהתאמה. הפאנלים חופפים. ב־118 וב־157 תמונות בהתאמה ירד סך ההתאמות. נשמור גם את התמונה המלאה כבקרה ל־Foundation. מודלי ה־YOLO לעיל אומנו על VisDrone וגלאי Transfer השתמשו במשקלי COCO ללא אימון על VisDrone בשלב הזה. ההשוואה אינה דירוג בתנאי אימון זהים.

### MoE V31–36 · עדכון תוצאות פנימיות ל־24 בדצמבר 2026

[דוח V31–36](ROUND_MOE3136_HE.md) · [מדדים מצטברים](../results/moe31_36_summary.json) · [שני מסלולי ההמשך](MOE_V37_42.md)

| AP50 למכונית באחוזים לפי פירוט מקורי / חצי / רבע | V30 | V36 היררכי | מומחה לפי מקור ידוע |
|---|---|---|---|
| Songdo | 94.68 / 93.58 / 87.55 | 97.95 / 97.51 / 92.71 | 98.69 / 98.50 / 94.35 |
| KIOS | 80.60 / 79.57 / 74.34 | 80.60 / 79.57 / 74.34 | 94.77 / 94.33 / 87.95 |

V36 בחר במשפחת הכביש ב־451 מתוך 500 תמונות Songdo בכל רמת פירוט. ב־KIOS בחר רק ב־38. ‏Person26 לבדו הגיע ל־89.47% בממוצע F1 לתמונה בפירוט המקורי, לעומת 89.52% בבחירת מומחה יחיד מיטבי בדיעבד. ב־VisDrone הותאמו 4,814 מתוך 18,033 מטרות קטנות (26.70%) לעומת 3,236 ב־V30. השווא בכל הגדלים עלה מ־19,748 ל־50,189. ב־pNEUMA נותרו 5 התאמות, 205 שווא ו־10,874 החמצות. אין קידום של V36. יש לבודד את השפעת הניתוב מאימון הגלאים ולבדוק שימור בכל רמות הפירוט.

### MoE V25–30 · עדכון תוצאות פנימיות ל־24 בדצמבר 2026

[דוח V25–30](ROUND_MOE2530_HE.md) · [נתונים מצטברים](../results/moe25_30_summary.json) · [המשך V31–36](MOE_V31_36.md)

| AP50 למכונית באחוזים לפי פירוט מקורי / חצי / רבע | מומחה לפי מקור | V24 | V26 ו־V27 |
|---|---|---|---|
| Songdo | 98.69 / 98.50 / 94.35 | 96.17 / 95.13 / 89.48 | 94.68 / 93.58 / 87.55 |
| KIOS | 94.77 / 94.33 / 87.95 | 93.53 / 79.57 / 74.34 | 80.60 / 79.57 / 74.34 |

שני הראוטרים בחרו רק ב־Renew38 בכל 2,220 מופעי המבחן. V30 נעל את V26. ב־VisDrone הוא התאים 3,236 מתוך 18,033 מכוניות קטנות (17.94%) עם 19,748 שווא בכל הגדלים. Renew28 התאים 5,888 (32.65%) עם 61,483 שווא. ב־pNEUMA התקבלו 5 התאמות, 205 שווא ו־10,874 החמצות ב־160 תמונות לפי מדד מרכזי הרכב. אין להסיק דירוג עולמי או ציון מעקב ממדדים אלה.

ב־V28–29 איחוד עם אריחים נבחר רק לאנשים ב־KIOS ברבע פירוט. נוספו 41 התאמות ושתי התרעות שווא. אף אחת משתי הגדרות המאמת הנלמד לא נבחרה. נשמור את המומחים הייעודיים כבקרות ונבדוק מחדש את בחירת המשפחה והמומחה בנפרד.

### MoE V20–24 ובדיקת Renew39 המתוקנת

[פירוט כל רמות הפירוט, קריאות ואובדן התאמות](ROUND_MOE2024_HE.md) · [נתונים](../results/moe20_24_summary.json) · [V25–30](MOE_V25_30.md)

| מבחן | בקרה / תוצאה באחוזים | החלטה |
|---|---|---|
| AP50 למכונית ב־Songdo המקורי | 98.69 / 96.17 ב־V24 | 1,462 התאמות פחות. לשמור את 28 |
| AP50 למכונית ב־KIOS המקורי | 94.77 / 93.53 ב־V24 | 5,446 התאמות פחות. לשמור את Person26 |
| KIOS רבע פירוט מדומה | 87.95 / 74.34 ב־V24. כל ארבעת המומחים הגיעו ל־90.42 | בקרה נוספת על העדפת 38 ועל עלות השילוב |
| Renew39 מתוקן, AP50 לקטנים ב־KIOS | 67.12 / 72.84 במיזוג מסף 0.65 | תוספת 702 התאמות ו־141 שווא. באימות נבחר פריים מלא |
| Renew39 מתוקן, AP50 לקטנים ב־Songdo | 79.75 / 77.98 באותו סף | שתי התאמות נוספות ו־295 שווא. נבחר סף 0.85 ששמר על הציון |

הספירות במיזוג כוללות את כל הגדלים. אלו מבחנים פנימיים. אין שינוי בדירוג העולמי.

### Renew36–41 · בדיקות זיהוי ומעקב

[תוצאות לפי רמת פירוט וספירות](ROUND_RENEW3641_HE.md) · [נתונים מצטברים](../results/renew36_41_summary.json) · [MoE V20–24](MOE_V20_24.md)

| מבחן | תוצאה | החלטה |
|---|---|---|
| Renew36 | שגיאת היטל סינתטי מתחת ל־0.001 פיקסל | נבדקו שש חלוקות |
| 37 מול 38, AP50 למכונית | Songdo ירד מ־96.01 ל־94.68, KIOS עלה מ־20.75 ל־80.60 | 38 התאמן גם על KIOS. המומחים הקיימים מובילים עם 98.69 ו־94.77 בהתאמה |
| 39–40 | נבחר פריים מלא בשני האתרים. בסף 0.60 אבדו 800 ו־1,198 התאמות בפירוט מקורי | החישוב החוזר לאחר הסרת המכסה מופיע למעלה. הציונים כאן קדמו לתיקון |
| 41, מעקב pNEUMA | IDF1 של 28.74 ו־201 החלפות זהות במדיניות שנבחרה באימות | נשארים עם 9-3. חלופת 12-7 הגיעה ל־28.90 במבחן בלבד |

### VisArena, Renew32–35 ו־Router V18

[טבלאות כל שבעת הגלאים ובדיקת השימור](ROUND_VISARENA_3641_HE.md) · [המשך הניסויים](RENEW3641.md)

| מבחן | תוצאה באחוזים | מסקנה |
|---|---|---|
| VisDrone, אנשים ומכוניות, פריים מלא | APsmall של Parking ‏2.99 מול YOLO26m ‏30.35 | פער בהעברה. מודלי הייחוס אומנו על VisDrone |
| VisDrone, ארבע מחלקות רכב, פריים מלא | APsmall של Songdo ‏1.23 מול YOLO26m ‏23.90 | באריחים Songdo ירד ל־0.22 ואיבד נטו 2,197 התאמות קטנות |
| Renew32 ו־33, AP50 לקטנים ברבע פירוט מדומה | Songdo ירד מ־64.17 ל־60.59, KIOS מ־49.23 ל־48.03 | לשמור את 28 ו־Person26 |
| Renew34, זיהוי חוזר מהאוויר | mAP ירד מ־19.72 ל־19.57, Rank-1 עלה מ־28.07 ל־28.95 | תוספת של הצלחה אחת מתוך 114 |
| Renew35, מעקב pNEUMA | IDF1 עלה מ־27.27 ל־28.74, MOTA הגיע ל־‎−29.40 | 19 החלפות זהות פחות, ללא אובדן התאמות |
| V18 מול V17 | 12 מתוך 13 ללא שינוי. ספקטרלי 57.3366 לעומת 57.3421 בהתאמה לסדר V17 ואז V18 | ירידת מחלקה 3, לשמור V17 |

### עדכון אחרי FSP, ‏Renew28–31 ו־Retrieval C+D

[דוח מפורט, השוואה לפי מחלקה וספירת הצלחות שאבדו](ROUND_FSP_RENEW28_31_HE.md) · [נתוני FSP](../results/fsp_summary.json) · [נתוני Renew וחיפוש](../results/renew28_31_summary.json)

כל שורה משווה לבקרה פנימית באותו מבחן. אין שינוי בדירוג העולמי על סמך הריצות האלה. הערכים באחוזים למעט Brier וספירות.

| משימה | מדד | בקרה | מועמד | החלטה |
|---|---|---:|---:|---|
| מיפוי מים Sen1Floods11 | mIoU בשני חיישנים / בהסתרה מדומה | 88.36 / 77.82 | 88.33 / 86.31 | לבדוק ניתוב לפי איכות. כשחיישן חסר המומחה היחיד עדיף |
| EuroSATSpatial, שישה פסים ושני זרעים | דיוק מקורי / חצי פירוט | 85.00 / 73.56 | 85.11 / 85.11 | לשמר נרמול מקורי ולבדוק אובדן הצלחות לפי מחלקה |
| Renew28 מול Tiny19, Songdo | AP50 מקורי / רבע פירוט | 77.93 / 57.74 | 79.54 / 64.02 | ברבע פירוט נוספו 1,275 זיהויים נכונים ו־294 שגויים. נדרש AP50 נפרד לקטנים |
| Renew29 מול Transfer21, HIT-UAV | AP50 אדם ורכב בלבד | 33.86 | 77.46 | זיהויי שווא של אנשים עלו מ־298 ל־532 |
| Renew30, כיול pNEUMA | Brier נמוך עדיף | 0.1974 | 0.1286 | אבדו 1,270 זיהויים נכונים בסף שנבדק |
| Renew31, pNEUMA באותם ספים | IDF1 / MOTA | 27.27 / −29.57 | 24.08 / 11.77 | הבקרה נבחרה באימות. הכיול פגע בשימור הזהות |
| Retrieval C מול A, VeRi רחוב | mAP / Rank-1 | 16.83 / 21.50 | 16.86 / 22.50 | עוד שתי הצלחות נטו ב־200 שאילתות. לבדוק זיהוי חוזר מהאוויר בנפרד |
| Retrieval D מול B, AID | mAP / Rank-1 | 90.56 / 92.80 | 90.83 / 92.50 | לשמר B למשימות שבהן התוצאה הראשונה חשובה |

[Renew32–35](RENEW3235.md) יבדוק גילוי עצמים קטנים, זיהוי חוזר אווירי וחיבור מסלולים. טרם נמדדו תוצאות.

### עדכון אחרי Atlas, Sensors63–70 ו־Renew24–27

| משימה | ביקורת | מועמד | מסקנה |
|---|---:|---:|---|
| VisDrone ב־Maps05, ‏mAP | 12.75 | 14.24 | שילוב פריים וחלונות. AP50 עלה מ־25.30 ל־27.56, אבל ב־24 תמונות מבחן היו פחות התאמות וזיהויי השווא עלו מ־18,007 ל־44,737. האימות השאיר את מודל הביקורת |
| LandCover.ai ב־Maps06, ‏mIoU | 31.19 | 34.98 | 15 תמונות בלבד, במסלול נפרד מ־Maps07 |
| LandCover.ai ב־Maps07, ‏mIoU | 82.46 | 81.87 | בחצי פירוט חל שיפור מ־75.02 ל־79.57. לשמור על המודל הקודם |
| BigEarthNet v2, ‏macro AP | 66.68 | 68.33 | ממוצע שני זרעים. אי אפשר להשוות ישירות ל־F1 בטבלה העולמית |
| HLS Burn Scars, ‏mIoU | 88.86 | 89.93 | שני זרעים, 89.59 ו־90.27. הממוצע גבוה ב־0.61 נקודות מ־Clay ונמוך ב־0.19 מ־Satlyst בטבלה. הבדלי פרוטוקול מונעים קביעת דירוג |
| שינוי ב־Landsat, ‏IoU לשינוי | 69.00 | 73.18 | האימות לא השתפר. התוצאה מתייחסת למבחן בלבד |
| KIOS, ‏AP50 מקורי / חצי / רבע | 64.43 / 58.12 / 45.69 | 66.98 / 62.51 / 49.39 | Person26 מצא יותר אנשים, זיהויי השווא במקור עלו מ־917 ל־958 |
| Songdo, ‏AP50 מקורי / חצי / רבע | 77.93 / 73.82 / 57.74 | 78.47 / 74.81 / 59.43 | אצל Tiny27 ירד מספר התמונות עם זיהוי אופנוע מ־67 ל־65 במקור |
| Router V17 מול V16 | 13 פאנלים | 13 תיקו | כל שבע המשפחות נותרו עם V16. הניסוי הבא בוחן החלפה רק בחלק מהקלטים |

ציוני VisDrone מתייחסים לפרוטוקול Maps עם מסכות. נתוני VisArena מוצגים בנפרד. כל המשקלים נשארים פרטיים. [פירוט ומדידות](ROUND_ATLAS_V17.md) · [Router V18 ובדיקת VisArena](ROUTER_V18.md)

### סיווג, חקלאות וסדרות זמן

| בנצ׳מרק או פאנל | תוצאת OpenAerialAI | פרוטוקול ומקור |
| --- | --- | --- |
| EuroSAT RGB · TorchGeo linear | **98.09%**, 5,297 מתוך 5,400. רווח סמך 97.69%–98.41% | [RGB01](FLAGSHIP_RGB02_HE.md), שבעה שמות מודל מקדימים אותנו. הפער מהמוביל 0.50 נקודת אחוז. התוצאה טרם הוגשה ללוח. נדרשות עוד 49 תשובות נכונות נטו ליעד 99% |
| EuroSAT RGB · 10 מחלקות | **98.65% Accuracy**, **98.62% macro F1** | Smart02, ראוטר, 5,400 במבחן. פרוטוקול פנימי נפרד מהדירוג הליניארי. [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) |
| EuroSAT 13 פסים | **99.11% Accuracy** Smart02. בריצת H, **99.19% ± 0.07** בממוצע ושיא **99.24%** | TerraMind Base, הפרדה בין ריצה יחידה לממוצע זרעים. [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) · [H–L](COLAB_RESULTS_HL_2026-12-21.md) |
| EuroSAT 6 פסים | **98.37% Accuracy**, **98.31% macro F1** | Smart02, תוצאת ראוטר ו־Prithvi full בשוויון ב־Accuracy. [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) |
| EuroSATSpatial · RGB / 13 פסים / 6 פסים | **95.22% / 94.33% / 88.78% Accuracy** | פאנלים נפרדים. מחקר מוקדם בדק שלוש מחלקות, שתי רזולוציות, ECE, NLL, Brier וזמן אינפרנס. [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) · [v0.14](COLAB_RESULTS_V014_2026-12-19.md) · [v0.15](COLAB_RESULTS_V015_2026-12-19.md) |
| EuroSAT RGB/Spatial · מחקרי התאמה והעברה | **90.44% Accuracy / 90.31% macro F1** בקסקדת RGB מוקדמת. **96.36%** במבחן D–E ו־**97.20%** במבחן fresh של הצמד | אלה מבחנים מקומיים מוקדמים עם תתי־מדגמים, בחירת ספים וזרעים שונים. [Land Cover](COLAB_RESULTS_LANDCOVER_2026-12-20.md) · [Adaptation](COLAB_RESULTS_ADAPTATION_2026-12-20.md) · [Tracks A/B](COLAB_RESULTS_TRACKS_AB_2026-12-20.md) · [Studies](COLAB_RESULTS_STUDIES_V2_2026-12-20.md) · [D–G](COLAB_RESULTS_DG_2026-12-20.md) |
| UC Merced · 21 מחלקות | **99.29% Accuracy**, **99.25% macro F1** | Smart02, 420 תמונות במבחן. מחקר Forest/River קודם מדד העברה בשתי מחלקות עם **63.00% Accuracy**. [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) · [העברה](COLAB_RESULTS_LANDCOVER_2026-12-20.md) |
| AID · 30 מחלקות | **98.90% Accuracy**, **98.86% macro F1** | Smart02, 2,000 תמונות. במחקר K, **89.67%** zero-shot ו־**96.20%** linear probe. [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) · [H–L](COLAB_RESULTS_HL_2026-12-21.md) |
| NWPU-RESISC45 · 45 מחלקות | **96.49% Accuracy**, **96.48% macro F1** | Smart02, 6,300 תמונות. מחקר J מדד **96.48% Accuracy** ו־**6.23 שניות ל־1,000 דוגמאות** לחישוב מותנה. [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) · [H–L](COLAB_RESULTS_HL_2026-12-21.md) |
| BigEarthNet v2 · 19 תוויות | **67.55% macro AP** ב־Smart02. במחקר K, **56.90% macro AP**, **65.52% micro F1** | קלט RGB. יש הפרדה בין דיוק רב־תוויתי לסדר הדירוג של המודל. [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) · [H–L](COLAB_RESULTS_HL_2026-12-21.md) |
| EuroSAT-SAR · רגיל / מרחבי | **86.71% Accuracy** ב־Sensors04, ממוצע. **80.12% Accuracy / 75.81% macro F1** במרחבי Sensors12 | סט רגיל ומרחבי נפרדים. [Sensors04](KAGGLE_RESULTS_SENSORS04.md) · [Sensors12](KAGGLE_RESULTS_SENSORS10_13.md) |
| Crop UCR · 24 מחלקות | **71.35% Accuracy**, **68.09% unseen Accuracy** ב־Sensors02. **65.34% Accuracy / 62.23% macro F1** ב־Unique Crop | הסרת כפילויות והגדרת unseen משנות את המכנה. [Sensors02](KAGGLE_RESULTS_SENSORS02.md) · [Sensors05–08](KAGGLE_RESULTS_SENSORS05_08.md) |
| BreizhCrops · balanced, NDVI, 10 פסים, FRH04/02 | **64.45% macro F1** בפיילוט המאוזן, **61.63%** ב־NDVI ו־**78.44%** ב־10 פסים ב־Sensors13. **77.80%** ב־FRH04 המסונן של V6, **58.54%** ב־FRH02 של V5 | ההשוואה בין גרסאות דורשת תמיכה זהה בכל מחלקה. V6 בוחן 23,088 חלקות. [Sensors05–08](KAGGLE_RESULTS_SENSORS05_08.md) · [Sensors10–13](KAGGLE_RESULTS_SENSORS10_13.md) · [V6](ROUTER_V6.md) · סיכום V5 מקומי (`artifacts/kaggle-1822b/18-22b-t4-x2-output/sensors1822-kaggle/summary.json`) |
| PanBench · סיווג אריח PAN | **94.08% Accuracy / 93.72% macro F1** במבחן Sensors11, **73.02% macro F1** בחיישנים חדשים של Sensors15, **50.88% macro F1** ב־IN של Sensors19 | פאנלים מקומיים לסיווג קרקע, בעוד PanBench משמש גם ל־pansharpening. [Sensors10–13](KAGGLE_RESULTS_SENSORS10_13.md) · [Sensors14–17](KAGGLE_RESULTS_SENSORS14_17.md) · סיכום Sensors19 מקומי (`artifacts/kaggle-1822b/18-22b-t4-x2-output/sensors1822-kaggle/summary.json`) |
| USGS 3DEP · קרקע מול אחר | **88.13% Accuracy / 68.80% macro F1** בפיילוט הראשוני. **48.72% macro F1** באתר Washington ב־V4, **72.88%** בפרוטוקול V5 | פרוטוקול נקודה מרכזית, תמיכות וחלוקה מקומיים. [Sensors03](KAGGLE_RESULTS_SENSORS03.md) · [Sensors14–17](KAGGLE_RESULTS_SENSORS14_17.md) · סיכום V5 מקומי (`artifacts/kaggle-1822b/18-22b-t4-x2-output/sensors1822-kaggle/summary.json`) |
| היפרספקטרלי · Pavia University, Salinas, GENLIB והעברה בין סצנות | **91.02% macro F1** ב־Pavia University ב־Sensors03. **96.03%** ממוצע ראוטר Salinas ב־Sensors22. **59.47%** ב־Brussels ו־**40.40%** ב־Washington DC ב־Sensors46–54 | פיצול מרחבי, שינוי סצנה ושינוי חיישן מציבים מבחנים שונים. קיים גם fit מקומי Munich בשלב 59, בלי סיכום מבחן סופי ל־Sensors55–62. [Sensors03](KAGGLE_RESULTS_SENSORS03.md) · Sensors22 מקומי (`artifacts/kaggle-1822b/18-22b-t4-x2-output/sensors1822-kaggle/summary.json`) · [Sensors28–36](SENSORS28_36_RESULTS.md) · [Sensors46–54](SENSORS46_54_RESULTS.md) |

### סגמנטציה, שינוי וגובה

| בנצ׳מרק או פאנל | תוצאת OpenAerialAI | פרוטוקול ומקור |
| --- | --- | --- |
| HLS Burn Scars | **89.51% mIoU** Smart02, **83.90%** Maps01/23 | Prithvi 300M full מול הפיילוט המקורי. H–L מודד גם Dice. [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) · [Maps23](COLAB_RESULTS_MAPS23.md) · [H–L](COLAB_RESULTS_HL_2026-12-21.md) |
| LandCover.ai | **82.46% mIoU / 89.88% Dice / 95.20% pixel Accuracy** ב־Maps04 | 1,602 תמונות. Maps23 מדד **81.89% mIoU**, כולל Road IoU של **61.45%**. Smart02 ופיילוט H–L הם ריצות נפרדות. [Maps04](../results/maps04_summary.json) · [Maps23](COLAB_RESULTS_MAPS23.md) · [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) |
| LEVIR-CD | **79.93% F1 לשינוי / 82.19% mIoU** | Vision3b, `difference` שנבחר בוולידציה. [פרוטוקול](VISION3.md) · סיכום מקומי (`artifacts/kaggle-vision3b/vision3b-t4-x2-output/vision3-kaggle/summary.json`) |
| Sen1Floods11 · מפת מים | **88.36% mIoU / 88.73% F1 למים** ב־Vision3b gated שנבחר בוולידציה. optical-only נצפה עם **88.70% mIoU**. **63.41% Water IoU** ב־Sensors21 | Sensors17 מדד גם סיווג chips, **93.01% Accuracy / 89.26% macro F1**. Vision3b מקומי (`artifacts/kaggle-vision3b/vision3b-t4-x2-output/vision3-kaggle/summary.json`) · Sensors21 מקומי (`artifacts/kaggle-1822b/18-22b-t4-x2-output/sensors1822-kaggle/summary.json`) · [Sensors17](KAGGLE_RESULTS_SENSORS14_17.md) |
| ESA WorldCover 2021 v200 | **51.28% mIoU** ל־V15 באיחוד N48E016 ו־N50E014. **53.82%** נצפה ל־39-all באותו פאנל | חלונות מקומיים ומיפוי מול תוויות המוצר של ESA. הפאנל החוזר ב־V15 נתן **46.13%**. [Sensors28–36](SENSORS28_36_RESULTS.md) · [Sensors37–45](SENSORS37_45_RESULTS.md) · [Sensors46–54](SENSORS46_54_RESULTS.md) |
| TUFSeg · RGB/תרמי/מיזוג | **6.16% foreground mIoU** ב־Renew2 במיזוג המקורי. **9.71%** ל־V15 בטיסות חוזרות ו־**9.90%** ב־MU_18 | IoU למחלקות קדמה בלבד, בחלונות ובטיסות מוגדרים. Renew2 מקומי (`artifacts/kaggle-renew2-5f4c8ac/review/renew2-kaggle/summary.json`) · [Sensors46–54](SENSORS46_54_RESULTS.md) |
| Krkonoše · נקודות ו־vertical span | **64.25% macro F1** נצפה בסיווג נקודה ב־LOW. **1.190 מ׳ MAE** לעומת **1.396 מ׳** בחיזוי טווח גובה ההחזרים | שני יעדים שונים על תתי־מדגמים מקומיים. [Sensors28–36](SENSORS28_36_RESULTS.md) · [Sensors46–54](SENSORS46_54_RESULTS.md) |
| Landsat 8 Natural Disaster Events · שינוי | **69.23% Change IoU** נצפה ל־42-siamese. **30.09%** ל־43-transformer שנבחר ב־V15 | אותם אירועי מבחן עבור ההשוואה המקומית. STTORM הוא מערך מבחן אחר, וסיכומו הסופי עדיין לא נמצא. [Sensors37–45](SENSORS37_45_RESULTS.md) · [Sensors46–54](SENSORS46_54_RESULTS.md) · [Sensors55–62](SENSORS55_62.md) |

### גילוי, חיפוש ומעקב

| בנצ׳מרק או פאנל | תוצאת OpenAerialAI | פרוטוקול ומקור |
| --- | --- | --- |
| VisDrone DET test-dev · פריים מלא | **12.76% mAP / 25.30% AP50 / 11.72% AP75 / 21.96% Recall@100** ב־Maps23 | 1,610 תמונות. Maps04 נתן **12.33% mAP**. להשוואת שרת רשמית נדרש גם אותו evaluator. [Maps23](COLAB_RESULTS_MAPS23.md) · [Maps04](../results/maps04_summary.json) |
| VisDrone · חלונות ואובייקטים קטנים | **26.57% AP50 / 20.22% small AP50** ל־Vision11 Faster R-CNN | Vision12 מדד גם precision, recall, small recall, F1 ואזעקות שווא לאריח. Vision13 בודק FCOS וענף הקשר. [Vision1012](VISION1012.md) · סיכום מקומי (`artifacts/kaggle-vision1012/vision1012-t4-x2-resume-2-output/vision1012-kaggle/summary.json`) · [Vision131617](VISION131617.md) |
| UAVDT · העברת גלאי VisDrone | **46.21% vehicle AP50** בפריימים מלאים ב־Vision16 context. **60.63% vehicle AP50 / 45.26% small vehicle AP50** בחלונות ב־Vision17 context | אותם 720 פריימים, ארבע מחלקות שאוחדו לתווית vehicle אחת. [Vision131617](VISION131617.md) · סיכום מקומי (`artifacts/kaggle-vision131617/vision131617-t4-x2-output/vision131617-kaggle/summary.json`) |
| HIT-UAV · נוכחות בתמונה / תיבות | **83.47% macro AP** לנוכחות ב־Sensors04, **81.13% AP50** לתיבות ב־Sensors09 | ארבע מחלקות ב־579 תמונות. בין המחלקות ב־Sensors09, **95.43% car AP50** ו־**89.91% person AP50**. [Sensors04](KAGGLE_RESULTS_SENSORS04.md) · [Sensors09](KAGGLE_RESULTS_VISION4_SENSORS09.md) |
| FLIR · העברה והתאמה תרמית | **53.63% AP50** ב־Sensors09 מול **3.58%** ב־Sensors06 | שלוש מחלקות משותפות. Sensors06 בוחן העברה ללא אימון FLIR, ו־Sensors09 מתאים עם נתוני FLIR לפיצול מתועד. [דוח המדידות](KAGGLE_RESULTS_VISION4_SENSORS09.md) |
| LLVIP · העברה תרמית | **42.28% pedestrian AP50** לזרע המוביל מבין שלוש מדידות | 600 תמונות IR, ללא התאמה ל־LLVIP. [פרוטוקול](VISION59.md) · סיכום מקומי (`artifacts/kaggle-vision59/vision59-t4-x2-output/vision59-kaggle/summary.json`) |
| Songdo Vision וקבוצת חניה KIOS | **77.45% AP50** ב־Songdo ל־tiny13 ו־**64.64% AP50** ב־KIOS ל־person12. המודל המשותף השיג **98.34% / 94.98% car AP50**, בהתאמה | ציוני car משותפים הם למחלקה אחת. נמדדו גם העברה בין האתרים, חלוקת תאורה והעברת RGB ל־HIT. Renew12–17 מקומי (`artifacts/kaggle-renew1217/review/renew1217/summary.json`) · Renew7–11 מקומי (`artifacts/kaggle-renew711-abc6b6b/review/renew711/summary.json`) |
| UEIKAP SAR · תיבות אנייה | **65.42% AP50** בפיילוט השבבים של Renew2 | חלוקה, גאומטריה ותוויות לפי Renew2. [פרוטוקול](RETRAIN2.md) · סיכום מקומי (`artifacts/kaggle-renew2-5f4c8ac/review/renew2-kaggle/summary.json`) |
| חיפוש סצנות · UC Merced Vision4b / AID Vision59 | **93.11% mAP / 95.71% Rank-1 / 98.57% Rank-5** ב־Vision4b. **87.10% / 90.90% / 95.20%** ב־Vision59 | מאגרי query ו־gallery נפרדים. Vision4b משתמש ב־210 שאילתות UC Merced ו־Vision59 ב־1,000 שאילתות AID. [פרוטוקול Vision4b](VISION4.md) · [תוצאות Vision4b](KAGGLE_RESULTS_VISION4_SENSORS09.md) · Vision59 מקומי (`artifacts/kaggle-vision59/vision59-t4-x2-output/vision59-kaggle/summary.json`) |
| Re-ID · UAVDT / VeRi-776 / SimVeRi / pNEUMA | UAVDT בתוך קליפ **51.90% mAP / 70.59% Rank-1**. VeRi המסונן **16.07% / 22.00% / 44.50% Rank-5**. SimVeRi **27.61% mAP / 42.79% Rank-1**. pNEUMA **19.29% / 28.07%** | הניסויים מודדים משימות חיפוש שונות, כולל מעבר מצלמות ובחירה בתוך רצף. [Vision4b](KAGGLE_RESULTS_VISION4_SENSORS09.md) · Vision59 מקומי (`artifacts/kaggle-vision59/vision59-t4-x2-output/vision59-kaggle/summary.json`) · Renew2 Colab מקומי (`artifacts/renew2-colab/summary.json`) |
| UAVDT · מעקב עם תיבות נתונות / end-to-end | **65.36% IDF1** עם תיבות ארכיון, **30.15% IDF1** בפיילוט מקצה לקצה | נבדקו גם דיוק ואחזור זהות, מעברי ID, קטיעות ותוצאות חיפוש מותנות בהתאמה התחלתית. [Vision59](VISION59.md) · סיכום מקומי (`artifacts/kaggle-vision59/vision59-t4-x2-output/vision59-kaggle/summary.json`) |
| pNEUMA D1 · מעקב מקצה לקצה | **27.27% IDF1 / ‎−29.57% MOTA**, **37.31% precision / 40.51% recall** ב־Renew7–11 | 160 פריימים במבחן וכלל התאמה מקומי לפי מרכז. לפיילוט pNEUMA עם תצפיות נתונות יש פרוטוקול נפרד. [Vehicle E2E](VEHICLE_E2E.md) · Renew7–11 מקומי (`artifacts/kaggle-renew711-abc6b6b/review/renew711/summary.json`) |

### מדדי תפעול וראוטרים

| משפחת מדדים | דוגמת תוצאה ומקור |
| --- | --- |
| כיול ואי־ודאות | ECE/ECE15, Brier, NLL, טמפרטורה, הפרשים מזווגים ורווחי סמך מתועדים במספר פרוטוקולים. [v0.14](COLAB_RESULTS_V014_2026-12-19.md) · [v0.15](COLAB_RESULTS_V015_2026-12-19.md) · [Smart02 CSV](../results/smart02_2026-12-21.csv) |
| Coverage ודיוק על דוגמאות שהתקבלו | BreizhCrops V4 FRH04 נתן **76.77% macro F1** על כל הדוגמאות, **77.99%** על אלו שהתקבלו, בכיסוי **92.98%**. [Sensors14–17](KAGGLE_RESULTS_SENSORS14_17.md) |
| עלות חישוב, זמן ומספר קריאות | Adaptation מדד קסקדה שמעבירה **8.9%** לדגם השני. v0.15 כולל זמני אינפרנס זוגיים לפי רזולוציה. Smart02 תיעד **30.854 CU**. המספרים תלויים בחומרה, עומס וקלט. [Adaptation](COLAB_RESULTS_ADAPTATION_2026-12-20.md) · [v0.15](COLAB_RESULTS_V015_2026-12-19.md) · [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) |
| ראוטרים ויציבות | V6–V8 מדדו דיוק, F1, כיסוי, היתוך ומספר קריאות באותם ניסויי יבול. Champions01 מרכז 27 שורות ב־12 קבוצות, עם 3 זרעים. דיווחי Sensors כוללים סטיות תקן לפי זרע וביצועים לפי אזור. [V6](ROUTER_V6.md) · [V7](ROUTER_V7.md) · [V8 ו־Champions01](ROUTER8_RESULTS.md) · [Sensors46–54](SENSORS46_54_RESULTS.md) |

### עדכון אחרי Renew18–23, Retrieval A+B ו־Sensors55–62

התוצאות הבאות מחליפות את תמונת המצב הקודמת עבור הריצות שהושלמו. התוצאות ההיסטוריות בטבלאות למעלה נשמרו להשוואה. השינויים נמדדים בנקודות אחוז. תוצאה גבוהה יותר במבחן אינה אישור להחליף מודל.

| משימה ומדד | קודם | מועמד | מסקנה |
|---|---:|---:|---|
| Songdo · AP50 מקורי | 77.45 | 77.93 | Tiny19 הוביל במבחן. האימות שמר על Tiny13. מספר הפריימים שבהם זוהה אופנוע ירד מ־72 ל־67 |
| Songdo · חצי ורבע פירוט | 50.04 / 12.86 | 73.82 / 57.74 | יתרון גדול בהקטנה מדומה. החלפת זיהויי המשאיות ב־Truck14 פגעה בתוצאה |
| KIOS · AP50 מקורי | 64.64 | 64.43 | זיהויי השווא של אנשים עלו מ־709 ל־917 |
| KIOS · חצי ורבע פירוט | 37.04 / 11.64 | 58.12 / 45.69 | דרוש אימות בתצלומים טבעיים ברזולוציה נמוכה |
| HIT-UAV · מכוניות בלבד, העברה ללא אימון תרמי | 29.68 | 35.29 | זיהויי השווא עלו מ־1,966 ל־2,911. אין להשוות לציון ארבע המחלקות של Sensors09 |
| pNEUMA · IDF1 | 27.27 | 19.38 | נשארים עם Pyramid ב־27.27 ועם משקל מראה 0.45. ‏Tiny19 העלה את מספר החלפות הזהות מ־220 ל־360 |
| VeRi · חיפוש רכב, mAP | 16.07 | 16.83 | Rank-1 ירד מ־22 ל־21.5. נוספו 12 הצלחות ואבדו 13 |
| AID · חיפוש סצנות, mAP | 87.10 | 90.56 | Rank-1 עלה מ־90.90 ל־92.80. נוספו 35 הצלחות ואבדו 16. זהו מבחן חיפוש נפרד מסיווג |
| WorldCover · mIoU באתרים החדשים שהוחזקו בצד | 43.49 | 51.57 | V16 השתפר בכל ארבעת האריחים |
| WorldCover · mIoU בפאנל fresh | 51.28 | 58.14 | באותו פאנל 57-fusion השיג 58.39 |
| TUFSeg · foreground mIoU במבחן / חיצוני | 9.71 / 8.24 | 11.59 / 6.53 | עלייה במבחן וירידה באתר חיצוני |
| יער LOW וספקטרום · macro F1 | 64.17 / 58.46 | 61.26 / 57.34 | שתי נסיגות |
| שינוי / הצפות STTORM · IoU חיובי | 30.09 / 6.58 | 30.09 / 6.58 | נשאר פער מול 42-siamese בשינוי כללי, 69.23 |

בסך הכול V16 השתפר בשישה מתוך 13 פאנלים, ירד בארבעה ונשאר ללא שינוי בשלושה. התוצאות אינן מעידות על דירוג עולמי בפרוטוקול אחיד.

[תוצאות Renew18–19 ו־Sensors55–62](ROUND_1819_5562.md) · [תוצאות Renew20–23 ו־Retrieval](RENEW2023.md#completed-run) · [ניסוי ההשוואה החדש ב־VisDrone](VISDRONE_ARENA.md)

### VisDrone — מה נותר לאמת

הציון ההיסטורי של Maps23 הושג עם מסכות שנוצרו מתוויות המבחן. הניסוי החדש משווה על פריימים ללא מסכות קלט, כולל מדידת עצמים קטנים בקואורדינטות המקור. תוצאות VisArena מופיעות בסעיף 3 ומוגבלות למחלקות המשותפות. ערכי UAV-DETR מהארכיון נשארים נקודת ייחוס חיצונית בלבד.

### ניסויים שסיכומם הסופי לא אותר בסביבת העבודה

ל־[VisionNext](NEXT.md) נמצא ארטיפקט הכנה בלבד בסקירה המקורית.
