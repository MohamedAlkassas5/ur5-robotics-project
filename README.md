# UR5 Robotic Arm — Kinematics Project

**Course:** Intelligent Autonomous Robotics — Eng. Noha
**Robot:** Universal Robots **UR5** — 6-DOF serial manipulator (6 revolute joints)
**Tasks:** Forward Kinematics **and** Inverse Kinematics (DH, Algebraic, Geometric, Jacobian) + ML models + GUI

---

## ترتيب النوت بوكس (شغلهم بالترتيب)

| # | Notebook | بيعمل ايه |
|---|---|---|
| 00 | `00_dataset_generation.ipynb` | بيعمل الداتا (motion log للـ UR5) وفيها noise و duplicates و missing و outliers |
| 01 | `01_data_exploration.ipynb` | head / info / describe، الروبوت والـ DOF والوحدات، joint angle distribution، رسومات، correlation |
| 02 | `02_data_cleaning.ipynb` | duplicates → missing (`?`) → outliers (IQR) → joint limits → FK residual check → حفظ الداتا النضيفة |
| 03 | `03_forward_kinematics.ipynb` | DH table + matrices، Algebraic (sympy)، Geometric، التحقق مقابل الـ reference، رسم الدراع / الـ workspace / الـ trajectory |
| 04 | `04_inverse_kinematics.ipynb` | IK تحليلي (geometric/algebraic، لحد 8 حلول) + Jacobian (Damped Least Squares)، trajectory tracking، singularities |
| 05 | `05_ml_models.ipynb` | Decision Tree / Random Forest / XGBoost / Deep Learning بيتعلموا الـ FK — مقارنة مع الـ DH + حفظ الموديلات |
| 06 | `06_evaluation.ipynb` | تجميع النتايج (mean / max error)، Discussion (limitations)، Conclusion، References |

## الملفات

```
robotic/
├── 00 … 06 *.ipynb          ← النوت بوكس
├── robot_kinematics.py      ← نفس دوال الـ FK / IK / Jacobian في ملف واحد (للـ GUI ونوت بوك 06)
├── app.py                   ← الـ GUI (Streamlit)
├── data/                    ← raw + clean dataset + نتايج FK / IK
├── models/                  ← الموديلات المحفوظة (pkl / keras) + ml_results.csv
├── figures/                 ← كل الرسومات (للتقرير)
├── .streamlit/config.toml   ← الـ dark theme
└── requirements.txt
```

## التشغيل

```bash
pip install -r requirements.txt
```

النوت بوكس: افتحهم في Jupyter / VS Code وشغلهم بالترتيب من 00 لـ 06 (لازم يبقى الفولدر الحالي هو `robotic`).

الـ GUI:

```bash
streamlit run app.py
```

### تابات الـ GUI
- **Forward Kinematics:** sliders للـ 6 joints → رسم 3D للدراع، x/y/z، roll/pitch/yaw، مصفوفة ⁰T₆، الـ Jacobian وفحص الـ singularity
- **Inverse Kinematics:** تدخل الـ pose المطلوب → حل تحليلي (كل الحلول) أو Jacobian DLS، وتبعت الحل للـ sliders
- **ML Prediction:** الـ 4 موديلات بيتوقعوا مكان الـ end-effector وبيتقارنوا بالـ DH FK
- **Trajectory Player:** animation لمسار من الداتا (measured مقابل FK)
- **Workspace:** الـ reachable workspace من configurations عشوائية
- **Results:** جداول النتايج وكل الرسومات

## أهم النتايج

| Task | Mean error | Max error |
|---|---|---|
| FK (DH = Algebraic = Geometric) vs measured | ~1.6 mm | ~4.9 mm |
| IK Analytical | ~0 mm (exact) | ~0 mm |
| IK Jacobian DLS (tracking) | ~0.02 mm | ~0.9 mm |
| ML — Deep Learning (best) | ~48 mm | ~190 mm |

## ملاحظة عن الداتا
الداتا **simulated** من الـ DH parameters الرسمية للـ UR5 مع sensor noise (~1 mm) ومشاكل زي الداتا الحقيقية
(duplicates / missing / glitches). ده بيخلينا نعرف الـ ground truth ونتأكد من صحة الـ FK والـ IK.
لو هتستخدم dataset حقيقي (زي Table30 UR5)، خلي أسماء الأعمدة زي:
`time(s), trajectory_id, q1(rad) … q6(rad), x(m), y(m), z(m), roll(rad), pitch(rad), yaw(rad)`
وابدأ من نوت بوك 01.
