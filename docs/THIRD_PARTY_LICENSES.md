# OpenAerialAI — ביקורת רישיונות ראשונית מקיפה (Third-party license review)
22.12.2026 | snapshot: [1f734be8](https://github.com/hackerlearnone-netizen/OpenAerialAI/commit/1f734be8ac8fc981f84c6beb9c5f981d4dfec553)

## מסקנה
אין אישור מסחרי גורף. הקוד המקורי Apache-2.0; חלק ניכר מהמודלים והנתונים מתירניים, אבל יש להחזיק ניסויים מוגבלים/לא ידועים מחוץ לגרסת מוצר. בביקורת המקור לא בוצעו אימונים ולא שונה הקוד. מסמך זה הועתק לתיעוד הפרויקט ב-22.12.2026. זהו מיפוי מקורות ציבוריים ולא חוות דעת משפטית או אישור סופי. לא נבדקו הקבצים הפרטיים או ה-runtime lock המלא; מקור שלא ניתן היה לאמת מסומן כלא מאושר. ציון ירוק מציין התאמה עקרונית בכפוף לתנאים, לא clearance.

## מקורות נתונים (כולל הכנה עתידית)
מקרא: ירוק = עקרונית ניתן למחקר, פרטי, מסחרי והפצה בתנאי רישיון; אדום = NC מפורש, מחקר/פרטי לא מסחרי בלבד לפי התנאים; צהוב = אין אישור גורף גם לשימוש פרטי/מחקרי, בדיקה/הרשאה נדרשת. הפצת משקלים נבדקת בנפרד.
| מקור | סטטוס | רישיון/הערה | פעולה/חלופה |
|---|---|---|---|
| EuroSAT RGB/MS | ירוק | [MIT מאת המחברים](https://github.com/phelber/EuroSAT); [Sentinel](https://cds.climate.copernicus.eu/licences/ec-sentinel) | שמירת קרדיט, תנאי מקור |
| EuroSATSpatial | ירוק | [TorchGeo split](https://huggingface.co/datasets/torchgeo/eurosat/tree/1ce6f1bfb56db63fd91b6ecc466ea67f2509774c) MIT, התמונות כפופות ל-EuroSAT | שמירת manifests וקרדיט |
| UC Merced | ירוק מותנה | [TorchGeo CC0](https://huggingface.co/datasets/torchgeo/ucmerced/tree/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a), [USGS terms](https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map) | בדיקת מקור וחריגים |
| RESISC45 | צהוב | [גרסה מדויקת unknown](https://huggingface.co/datasets/timm/resisc45/tree/fe12fc5f1b7606543b0355eda392f1ddc54625c6) | אישור זכויות או מקור מתירני כגון UC Merced / NAIP + תיוג מורשה |
| AID | צהוב | [mirror](https://huggingface.co/datasets/isaaccorley/aid), [Google Earth upstream](https://captain-whu.github.io/AID/), no specified license | אישור בעל זכויות, או NAIP ומאגר תיוג מורשה |
| LandCover.ai sample | אדום | [sample](https://huggingface.co/datasets/isaaccorley/landcoverai), המקור CC BY-NC-SA 4.0 | ESA WorldCover, נתונים ותיוג בבעלות |
| LandCover.ai TACO | אדום | [exact mirror](https://huggingface.co/datasets/isp-uv-es/landcover-ai-taco/tree/cfacfca68c01022f2a9404e9321daaca0a10e3d0), CC BY-NC-SA 4.0 | ESA WorldCover CC BY 4.0 / NAIP; לא תחליף זהה ברזולוציה |
| BigEarthNet v2 | ירוק מותנה | [GEO-Bench2](https://geo-bench-2.readthedocs.io/en/latest/), CDLA-Permissive-1.0, מקור Sentinel/CORINE | [תנאי Results](https://cdla.dev/permissive-1-0/) ותיעוד מקור |
| Burn Scars | ירוק מותנה | [GEO-Bench2 mirror](https://huggingface.co/datasets/aialliance/burn_scars), labels CC BY 4.0, HLS/Landsat/Sentinel | קרדיט ותיעוד מקור |
| EuroSAT-SAR | ירוק מותנה | [pinned MIT](https://huggingface.co/datasets/wangyi111/EuroSAT-SAR/tree/0c8997d72b71af1ff162e33ab0bce265d9430083), Sentinel terms | אימות גרסה + קרדיט |
| HIT-UAV v1.2.1 | ירוק מותנה | [official Zenodo CC0](https://zenodo.org/records/7633134), בדיקת התאמה למראה ולגרסה | בדיקת פרטיות וזכויות נוספות; שימושים חוקיים בלבד |
| VisDrone 2019 DET | צהוב | [upstream](https://github.com/VisDrone/VisDrone-Dataset), [issue 55](https://github.com/VisDrone/VisDrone-Dataset/issues/55); הרשאת מסחור לא אומתה | אישור כתוב או תמונות/תיוג מורשים למטרה אזרחית |
| Crop | צהוב | [archive](https://www.timeseriesclassification.com/description.php?Dataset=Crop), [Zenodo](https://zenodo.org/records/11186344), FORMOSAT-2; רישיון מקור מדויק לא אומת | Sentinel-2 + USDA CDL / תוויות בעלות זכויות ברורות |
| Pavia University | צהוב | [upstream](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes), MIT של HybridSN אינו בהכרח רישיון התמונות | נתוני NASA AVIRIS/EMIT לאחר אימות מוצר ותוויות |
| lidR Megaplot + MixedConifer | צהוב | [pinned files](https://github.com/r-lidar/lidR/tree/f40d4688ec926588e58f21db55d081525174159c/inst/extdata), רישיון נתוני המקור לא אומת | USGS 3DEP / NEON CC BY 4.0 |
| PanBench WV3/WV4 | צהוב | [pinned mirror](https://huggingface.co/datasets/XavierJiezou/pansharpening-datasets/tree/de64fdad7fa8aa4606ad50795d628fa1cd6b5d0c); זכויות תמונות ספק מסחרי לא אומתו | Landsat 8/9 band 8 (15m, לא שקול ל-WorldView) |
| FLIR (Sensors06 הערכה, Sensors09 אימון אופציונלי) | צהוב | [Roboflow 100](https://universe.roboflow.com/roboflow-100/flir-camera-objects) מציין CC BY 4.0. [פרטי הבדיקה והייחוס](FLIR_RIGHTS.md) | תנאי הספק לגבי תמונות המקור בעותק צד שלישי לא אומתו. ברירת המחדל נשארת ללא אימון תרמי |
| BreizhCrops (Sensors08, מתוכנן) | צהוב | [mirror](https://huggingface.co/datasets/sokhymera/breizhcrops), [upstream](https://breizhcrops.org/), אין אימות רישיון הנתונים; רישיון קוד GPL-3.0 אינו רישיון נתונים | Sentinel-2 + USDA CDL/נתוני גידולים מורשים |

## משקלי מודלים
Apache-2.0/MIT מאפשרים שימוש מסחרי, פרטי, מחקרי והפצה לרבות שילוב מוצר סגור בכפוף להודעות ולזכויות צד שלישי; לא מכשירים נתונים מוגבלים. לגבי תמונות ImageNet ו-COCO ראו [ImageNet access](https://image-net.org/accessagreement), [COCO terms](https://cocodataset.org/dataset/termsofuse.htm), [TorchVision disclaimer](https://github.com/pytorch/vision/blob/main/docs/source/models.rst).
| מקור | רישיון / מצב |
|---|---|
| [DINOv2 Small](https://huggingface.co/facebook/dinov2-small), [Base pinned](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415), [Large](https://huggingface.co/facebook/dinov2-large) | Apache-2.0; Base אומת ב-revision, Small/Large כרטיס נוכחי |
| [TerraMind Tiny](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-tiny), [Base pinned](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base/tree/fb96c70d0a5f68dcc44030b89cbfd8ec3fb0c67a) | Apache-2.0 |
| [Prithvi tiny-TL](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL/tree/335eadc2c45ad5abe7bd307223e1c48c5b60c41b), [300M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M/tree/9eb1b1102806593963daa333bcc491b1c6f8562f) | Apache-2.0 pinned |
| [MobileNetV3-Small](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k) | Apache-2.0 card; אימות מקור ImageNet |
| [RemoteCLIP pinned](https://huggingface.co/chendelong/RemoteCLIP/tree/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38) | אין רישיון משקלים מפורש שאומת; [קוד Apache](https://github.com/ChenDelong1999/RemoteCLIP). בקשת אישור או DINOv2/TerraMind |
| [GeoRSCLIP pinned](https://huggingface.co/Zilun/GeoRSCLIP/blob/4920188e6eba4e711ef9848cfd7cb77e874ee33f/README.md) | cc לא מוגדר; אין אישור מסחרי. DINOv2/TerraMind או רישיון מפורש |
| [Sentinel1 MoCo](https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco/tree/78659dc90b7b27c97bd381380f8dcbb834c64359) | CC BY 4.0 בכרטיס נוכחי; קרדיט ותיעוד שינוי |
| TorchVision resnet18-f37072fd.pth ו-fasterrcnn_resnet50_fpn_coco-258fb6c6.pth | לא הוכח רישיון משקלים מפורש; ספריית BSD אינה ערובה |
| [Chronos tiny](https://huggingface.co/amazon/chronos-t5-tiny), [small](https://huggingface.co/amazon/chronos-t5-small) | Apache-2.0 כרטיס נוכחי; מתוכנן Sensors08, יש לאמת revisions |

### Arena registry, כולל מועמדים שלא אומנו ב-Smart02
| משקל מדויק | רישיון שנמצא |
|---|---|
| [resnet50.a1_in1k@7672686](https://huggingface.co/timm/resnet50.a1_in1k/tree/767268603ca0cb0bfe326fa87277f19c419566ef) | Apache-2.0 pinned |
| [convnext_tiny.fb_in22k_ft_in1k@bc48a87](https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k/tree/bc48a87f119bae1b06418f5340bfa97ef75d4609) | Apache-2.0 current card; pinned unreadable |
| [swin_tiny_patch4_window7_224.ms_in1k@4cc3a72](https://huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k/tree/4cc3a7275b50b53a7bec45f32c236ebe64227cff) | MIT pinned |
| [deit_small_patch16_224.fb_in1k@91327a9](https://huggingface.co/timm/deit_small_patch16_224.fb_in1k/tree/91327a9c99f98fe6b524cd4d397b7226b80e1365) | Apache-2.0 current card; pinned unreadable |
| [vit_small_patch16_224.dino@10e440b](https://huggingface.co/timm/vit_small_patch16_224.dino/tree/10e440b8a34dfd657a90f2fcaa988c6b6a2f0da4) | Apache-2.0 pinned |
| [vit_base_patch16_224.dino@4735e39](https://huggingface.co/timm/vit_base_patch16_224.dino/tree/4735e392aa9f07d74d9aa296f7be800da73699df) | Apache-2.0 pinned |
| [vit_base_patch16_224.mae@a64dffd](https://huggingface.co/timm/vit_base_patch16_224.mae/tree/a64dffd137c0cc3b09d9a1f55fa70fbddd3bf53a) | CC BY-NC 4.0 pinned |
| [vit_small_patch16_224.augreg_in21k_ft_in1k@7e2c556](https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k/tree/7e2c55630205e1266030f18370f4c6ed1a514b52) | Apache-2.0 pinned |
| [vit_base_patch16_224.augreg_in21k_ft_in1k@2ec9fb3](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k/tree/2ec9fb3d7bb664aac471ac44582c94d18de33780) | Apache-2.0 current card; pinned unreadable |
| [vit_small_patch14_reg4_dinov2.lvd142m@c04b519](https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m/tree/c04b5193082a8d5b0c4856c7937384a48136c5de) | Apache-2.0 current card; pinned unreadable |
| [vit_base_patch14_reg4_dinov2.lvd142m@3b06466](https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m/tree/3b06466a5548c52b8b98822e1390987695fcbf82) | Apache-2.0 pinned |
MAE לא היה ב-shortlist Smart02 אך נכלל ב-registry של Arena ועשוי להיטען בשלב CPU. לא הוכח אימון שלו. חלופה DINOv2 או מודל מתירני. כרטיסים נוכחיים אינם תחליף לארכיון התנאים המדויקים.

## תוכנה ותלויות
Direct imports + optional pins from [pyproject.toml](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/pyproject.toml), notebook builders וכל קבצי Python של הפרויקט מלבד tests. רישיונות משפחה/מטא-דאטה; אין pip freeze של הסביבות הפרטיות.
- Apache-2.0: timm 1.0.15, transformers 5.24.1, safetensors 0.8.0, lightning 2.6.0, pyarrow >=18, requests, modal 1.7.0 (אופציונלי; אינו הרשאה לשירות הענן).
- TerraTorch 1.2.5: Apache-2.0 בעיקר, רכיבי MIT לפי upstream; TorchGeo 0.8.1 MIT. [TerraTorch LICENSE](https://github.com/torchgeo/terratorch/blob/main/LICENSE); [TorchGeo](https://github.com/torchgeo/torchgeo/blob/main/LICENSE).
- MIT: open_clip_torch 2.32.0, segmentation-models-pytorch 0.5.0, lazrs 0.9.0.
- BSD: torch, torchvision, numpy >=1.26, scipy, scikit-learn >=1.5, rasterio (1.5.2 או >=1.4.3), laspy 2.7.0 (BSD-2-Clause), pycocotools 2.0.11 (FreeBSD).
- Pillow >=10: MIT-CMU/HPND לפי גרסה; packaging >=23: Apache-2.0 OR BSD-2-Clause. Python PSF; CUDA/cuDNN/NVIDIA רכיבים קנייניים ותנאי הפצה נפרדים, Colab/Kaggle ספקי שירות ותנאים נפרדים.
- נדרש SBOM בפועל עם pip freeze, רישיונות חבילות ותוכן wheels, תלויות מעבר (כולל GDAL, native binaries, CUDA ו-Rust libraries), וגרסאות. אין הוכחה לכל התלויות העקיפות. אין תמיכה גורפת ב-distribution לפני בדיקה.

## פעולות ומדיניות
1. לאסור על סימון commercial-cleared ללא תיק זכויות לכל בסיס, נתון, adapter, checkpoint, router, calibration, teacher ושימוש בתוצר.
2. להפריד בין ניסויי מחקר קיימים לבין ייצור מסחרי. לא למחוק תוצאות או משקלים על בסיס הערכה זו; לשמור בנפרד תחת ההרשאות המתאימות. לא להמשיך שימוש במקור לא ברור עד בירור.
3. לבקש הרשאה כתובה הכוללת אימון, בדיקה, מסחור, SaaS, הפצה, קוד סגור, משקלים נגזרים ותוצרי inference.
4. אם אין הרשאה: לשמור את האלגוריתם והידע הכללי, אך לאמן בעתיד גרסה עצמאית על רכיבים מורשים. להיזהר מ-warm-start, LoRA, distillation או gate הנשענים על תוצרים לא מאושרים. אין טענה שכל משקל הוא נגזרת משפטית של הנתונים.
5. לעדכן NOTICE ו-data/sources.json (הם לא מעודכנים), לשמור רישיון ו-revision/hash לכל מקור ושרשרת אימון, owners ותרומות, התקנות, מגבלות שימוש ותנאי ספקים. לא בוצעו שינויים.
6. בישראל: [עמדת משרד המשפטים 18.12.2022](https://www.gov.il/BlobFolder/legalinfo/machine-learning/he/18-12-2022.pdf) מדברת על אפשרות חריגי זכויות יוצרים בתנאים, לא אישור מוחלט; יש לבדוק חוזים, זכויות מאגרי נתונים, פרטיות והדינים של שווקי יעד. [Creative Commons AI guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/) ו-[CC BY-NC-SA legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode). לגבי קוד Apache ראו [רישיון](https://www.apache.org/licenses/LICENSE-2.0).

## חלופות: מקורות ראשוניים
[ESA WorldCover CC BY 4.0](https://esa-worldcover.org/en/data-access); [NAIP](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/); [USGS 3DEP](https://www.usgs.gov/3d-elevation-program/about-3dep-products-services); [NEON usage policies](https://www.neonscience.org/usage-policies); [Landsat 8](https://www.usgs.gov/landsat-missions/landsat-8); [USDA CDL](https://catalog.data.gov/dataset/cropland-data-layer); [NASA AVIRIS](https://aviris.jpl.nasa.gov/html/data.html). החלופות אינן מבטיחות ביצועים זהים או תיוג שקול; יש לבדוק רישיון מהדורה וספק לפני השימוש.


## גבולות התיעוד / Documentation boundary
This is the existing preliminary source review, not a license grant, legal opinion, or new verification of private runtime artifacts. The text of each actual component license and copyright notice at its exact downloaded revision controls; the canonical terms and archive checklist are in [licenses/README.md](../licenses/README.md). Unknown, conditional and proposed entries must remain distinct from completed runs. No scope of use is authorized simply by appearing in this inventory. The existing machine-readable candidate registry is preserved as-is to avoid changing runtime behavior; this document supersedes it only as a broader human-readable review.
