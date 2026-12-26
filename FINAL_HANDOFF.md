# OmniTrack-MOT — التسليم النهائي

التاريخ: 2026-12-26

## الحالة والنطاق

المشروع ما زال أداة جامعية للتتبع متعدد الأشخاص على MOT17. لم تتغير خوارزميات التتبع أو إعداداتها أو نتائج التجارب المحفوظة. أُصلح اسم وضع التتبع في أداة تشخيص الهوية حتى لا يظهر اسم sequence على أنه mode؛ كما أضيفت مسؤوليات الأعضاء إلى README وجُمعت ملاحظات التسليم والمناقشة في هذا الملف.

### تصنيف الملفات

**A — أساسي للتشغيل أو لمسؤولية عضو:** ملفات `src/omitrack/` الخاصة بـ`data_io`, `download_mot17`, `kalman`, `association`, `appearance`, `tracker`, `run_sequence`, `evaluate`, `visualize`, و`live_demo`؛ وملفات `configs/`, `tests/`, `pyproject.toml`, `requirements.txt` و`README.md`.

**B — مساعد للتجارب أو المناقشة:** `src/omitrack/audit_ids.py` أداة تشخيص اختيارية؛ الدفاتر الثلاثة؛ نتائج التتبع والتقييم ودراسة الإعدادات في `outputs/`؛ فيديوهات العرض وصور العينات؛ وملفات الرسوم والإحصاءات والمراجع التاريخية في `report/`. هذه الملفات لا تُطلب لتشغيل Tracker الأساسي.

**C — مكرر أو مؤقت أزيل:** جُمعت تقارير `report/verification.md`, `report/short_report.md`, `report/team_discussion_guide.md`, و`report/finalization_report.md` في هذا الملف لتجنب تكرار نفس النتائج والشرح. أزيل سجل pytest القديم وملفات cache المولدة؛ بقيت الاختبارات ومخرجات CSV والرسوم والنتائج الأصلية.

## الأعضاء الثمانية ومسار البيانات

| العضو | الملفات والدوال الأساسية | الفكرة والمدخلات والمخرجات | الاتصال |
| --- | --- | --- | --- |
| 1. Data I/O & Preprocessing | `data_io.py`: `read_sequence_info`, `load_detections`, `preprocess_detections`, `group_by_frame`; `download_mot17.py` | ملفات MOT17 → detections مرتبة بصناديق XYXY، مع فريمات فارغة عند الحاجة | يجهز البيانات للـRunner؛ GT يذهب للتقييم ولا يدخل قرار التتبع. |
| 2. Kalman Filter | `kalman.py`: `box_measurement`, `KalmanBox.predict`, `KalmanBox.update` | صندوق → قياس مركز وحجم، وتوقع/تصحيح حالة 8 قيم ثابتة السرعة | Tracker يستعمله في Kalman وHungarian وFull. |
| 3. Data Association | `association.py`: `iou_matrix`, `greedy_match`, `match`, `assign_cost` | صناديق متوقعة وكشوف → أزواج one-to-one وفهارس غير مطابقة | يزوّد Tracker بنتيجة الربط بين الفريمات. |
| 4. Appearance Features | `appearance.py`: `extract_feature`, `appearance_cost`, `update_feature` | صورة BGR وصندوق → histogram HSV ومسافة لونية | Full يخلط المسافة مع IoU داخل Hungarian. |
| 5. Core Tracker | `tracker.py`: `Tracker.update`, `Tracker._advance`, `build_tracker` | detections `(N,5)` وإطار عند الحاجة → tracks `(M,5)` مع IDs | يدير prediction والمطابقة والتأكيد والحذف والـIDs. |
| 6. Runner & Evaluation | `run_sequence.py`: `run_sequence`, `write_results`; `evaluate.py`: `validate_result`, `evaluate_results` | تسلسل → ملف MOTChallenge؛ ملف وGT → MOTA وIDF1 وHOTA | يشغّل Tracker بترتيب الفريمات ثم يقيّم الناتج. |
| 7. Visualization & Ablation | `visualize.py`: `render_sequence`, `save_tracking_samples`; `notebooks/ablation.ipynb` | صور ونتائج محفوظة → فيديو وعينات ومقاييس مقارنة | يعرض خرج Runner ويقارن الأوضاع والإعدادات المحفوظة. |
| 8. Live Demo & Packaging | `live_demo.py`: `run_demo`, `main`; `pyproject.toml` | فيديو/كاميرا ووزن YOLO → detections وIDs وعرض أو MP4 | YOLO يستدعي `build_tracker` نفسه؛ إعداد الحزمة يعرّف التبعيات والأوامر. |

الأوضاع الأربعة مختلفة في التنفيذ: Basic يستخدم IoU وGreedy، Kalman يضيف توقع الحركة، Hungarian يستخدم Kalman مع assignment عالمي، وFull يضيف histogram HSV إلى كلفة Hungarian.

## التعديلات وسببها

- أضيف جدول مسؤوليات مختصر إلى README ليتطابق مع تقسيم الأعضاء ويبين الدوال ومسار البيانات.
- استُبدلت التقارير النصية المتداخلة بملف handoff واحد.
- أضيف تجاهل أوزان YOLO ومحركات ONNX وملف فيديو التتبع الكبير إلى `.gitignore`. تبقى ملفات العرض في ZIP المحلي، ولا تدخل بالخطأ في Git.
- عُدّل حقل `mode` في `audit_ids.py` ليقرأ اسم وضع التتبع من مجلد `tracks` الأب، وأضيف assertion في اختبار التكامل. لم تتغير خوارزميات أو نتائج التتبع المحفوظة.
- لم تُحذف أي تجربة أو نتيجة تتبع.

## الاختبارات والنتائج

أُعيد تشغيل الأمر `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 /tmp/omni_venv/bin/python -m pytest tests/ -v`: **36 passed، بلا فشل أو تخطٍ**. ثم استُخرج ZIP وشُغّلت عليه الاختبارات نفسها: **36 passed**. الاختبارات خليط من اختبارات وحدات بمدخلات اصطناعية واختبار تكامل للتسلسل والملفات؛ نجاحها وحده ليس دليل أداء على MOT17.

شُغلت أوضاع Basic وKalman وHungarian وFull على `MOT17-02-FRCNN` الحقيقي، وكانت ملفات الخرج الأربعة مطابقة بايتًا ببايت للنتائج المحفوظة: 7,880 و7,862 و7,872 و7,873 صفًا بالترتيب.

أُعيد تقييم Hungarian لكل مجموعة كاشف منفصلة على مجموعاتها السبع. المقاييس المجمعة المحفوظة والمتحقق منها:

| مجموعة الكشف | MOTA | IDF1 | HOTA |
| --- | ---: | ---: | ---: |
| DPM | 20.50% | 33.33% | 27.54% |
| FRCNN | 48.68% | 53.66% | 46.94% |
| SDP | 63.05% | 62.21% | 51.58% |

تفاصيل كل sequence موجودة في `outputs/evaluation/hungarian/{DPM,FRCNN,SDP}/OmniTrack/pedestrian_detailed.csv`.

مقارنة الأوضاع و12 إعدادًا موجودة في `outputs/study/metrics.csv` مع ملفات التتبع والتقييم لكل إعداد. على MOT17-02-FRCNN، سجلت Basic: 32.30 MOTA و40.25 IDF1 و35.26 HOTA؛ Full: 32.29 و39.87 و35.01. لذلك لا تُظهر هذه التجربة أن Full أفضل من Basic. لم تُغيّر النتائج لتحسين ترتيبها.

تحققت من ملفات النتائج الاثني عشر بصيغة MOTChallenge، وطابقت أرقام كل variant في `outputs/study/metrics.csv` مع `COMBINED_SEQ` في CSV التقييم المقابل. لم أعد تشغيل كل تجربة من تجارب الإعدادات الاثنتي عشرة.

أُعيد تشغيل تدقيق الهوية على ملفات الأوضاع الأربعة وصُحح حقل mode. في sequence واحدة ظهر تقاطع أفقي واحد؛ احتفظت الأوضاع الأربعة بالهويتين خلاله. الأرقام أدناه من مطابقة كل فريم مع GT عند IoU 0.5، وليست IDSW الخاصة بـTrackEval:

| Mode | انتقالات متجاورة | تغييرات ID | عودة بعد فجوة ضمن max_age مع نفس ID | التقاطعات الثابتة |
| --- | ---: | ---: | ---: | ---: |
| Basic | 6,182 | 9 | 91/116 | 1/1 |
| Kalman | 6,179 | 16 | 87/119 | 1/1 |
| Hungarian | 6,179 | 32 | 85/118 | 1/1 |
| Full | 6,182 | 14 | 91/119 | 1/1 |

الفيديو المحفوظ للتتبع 600 فريم بدقة 1920×1080 و30fps، وملف YOLO demo المحفوظ 60 فريم بدقة 960×540 و30fps. فُحصت عينتا `id_switch` و`success` بصريًا. هذه العينة القصيرة لا تثبت استقرار الهوية عند كل تقاطع أو اختفاء في كل sequence.

## التشغيل والقيود

```bash
python -m pip install -e '.[test,evaluation]'
pytest tests/ -v
omnitrack-run --data data/MOT17/train --sequence MOT17-02-FRCNN --output outputs/full --mode full --config configs/tracker_config.yaml
omnitrack-evaluate --data data/MOT17/train --results outputs/full --output outputs/evaluation/full/FRCNN --detector FRCNN
```

في التحقق المحلي أُعيد تشغيل الوحدات الأربعة على `/tmp/omni_mot17/train/MOT17-02-FRCNN` إلى `/tmp/omni_scopecheck/<mode>` وقورنت الملفات بـ`outputs/study/<mode>/tracks/`؛ تطابقت الأربعة. كما شُغلت `omitrack.evaluate` على DPM وFRCNN وSDP كلٌّ على حدة إلى `/tmp/omni_scopecheck/evaluation/<detector>` وطابقت ملفات CSV المحفوظة. عادت أوامر `--help` للوحدات الخمس `run_sequence`, `evaluate`, `visualize`, `live_demo`, و`audit_ids` بالرمز 0.

التقييم يعمل على Ground Truth لتدريب MOT17 المتاح فقط. يلزم وجود صور التسلسل لتشغيل Full أو إنتاج visualization. وزن `yolov8n.pt` مطلوب لديمو YOLO لكنه غير مضمّن؛ webcam والواجهة التفاعلية لم تُختبرا. توجد نسخة فيديو YOLO مسجلة ضمن مخرجات المشروع، لكنها لا تثبت أن الكاميرا الحية تعمل.

## GitHub والحكم النهائي

تعذر فحص مستودع GitHub أو رفع commit في هذه الجلسة: مجلد المشروع المحلي ليس Git repository، وأمر `git ls-remote` فشل لأن اسم `github.com` لم يُحل عبر DNS، كما تعذرت قراءة صفحة المستودع. لم أبدأ تاريخ Git جديدًا ولم أستخدم force push؛ لذلك لا يوجد commit رفعته ولا أستطيع تأكيد وجود هذه النسخة على GitHub.

الحكم: الأجزاء الأساسية الثمانية موجودة ومتصلة حسب العقود الحالية، والأوضاع والتقييم على MOT17 موثقة بنتائج فعلية. النسخة مناسبة للمناقشة الجامعية بعد تجهيز بيانات MOT17؛ الديمو الحي بالكاميرا يظل غير متحقق. راجع قيود البيانات والوزن والرفع قبل اعتبار التسليم مكتملًا.
