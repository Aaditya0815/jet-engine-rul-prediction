"""Build presentation.pptx from the project's figures and results.   Run after main.py:  python make_slides.py"""
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

NAVY, ORANGE, BLUE = RGBColor(0x0D, 0x36, 0x6B), RGBColor(0xEB, 0x68, 0x34), RGBColor(0x2A, 0x78, 0xD6)
GRAY, WHITE = RGBColor(0x52, 0x51, 0x4E), RGBColor(0xFF, 0xFF, 0xFF)
FIG = "results/figures/"
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def slide(title):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.0))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    text(s, title, 0.5, 0.2, 12, 0.7, 28, WHITE, True)
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(1.0), prs.slide_width, Inches(0.06))
    line.fill.solid(); line.fill.fore_color.rgb = ORANGE; line.line.fill.background()
    text(s, str(len(prs.slides)), 12.6, 7.0, 0.5, 0.4, 11, GRAY)
    return s


def text(s, t, x, y, w, h, size=18, color=RGBColor(0x0B, 0x0B, 0x0B), bold=False, align=PP_ALIGN.LEFT):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text, p.alignment = t, align
    p.font.size, p.font.color.rgb, p.font.bold = Pt(size), color, bold


def bullets(s, items, x, y, w, h, size=18):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sub = it.startswith("-")
        p.text = ("    – " + it[1:].strip()) if sub else "• " + it
        p.font.size = Pt(size - 3 if sub else size)
        p.font.color.rgb = GRAY if sub else RGBColor(0x0B, 0x0B, 0x0B)
        p.space_after = Pt(8)


def image(s, path, x, y, w, h):
    iw, ih = Image.open(path).size
    k = min(Inches(w) / iw, Inches(h) / ih)
    W, H = int(iw * k), int(ih * k)
    s.shapes.add_picture(path, Inches(x) + (Inches(w) - W) // 2, Inches(y), Emu(W), Emu(H))


def box(s, t, x, y, w, h, color):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = color; b.line.fill.background()
    p = b.text_frame.paragraphs[0]
    b.text_frame.word_wrap = True
    p.text, p.alignment = t, PP_ALIGN.CENTER
    p.font.size, p.font.bold, p.font.color.rgb = Pt(13), True, WHITE


def table(s, rows, x, y, w, h, size=13):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j)
            c.text = str(v)
            c.text_frame.paragraphs[0].font.size = Pt(size)
            c.text_frame.paragraphs[0].font.bold = i == 0


res = pd.read_csv("results/metrics.csv")
cross = pd.read_csv("results/cross_condition.csv")
summ = pd.read_csv("results/dataset_summary.csv")

# 1 Title
s = slide("UML501: Machine Learning — Project Presentation")
text(s, "Condition-Aware Machine Learning for", 0.8, 1.8, 12, 0.7, 34, NAVY, True)
text(s, "Jet Engine Degradation Prediction Under Changing Operating Conditions", 0.8, 2.55, 12, 0.8, 25, NAVY, True)
text(s, "Remaining Useful Life (RUL) Estimation & Maintenance Triage on NASA C-MAPSS", 0.8, 3.6, 12, 0.6, 19, GRAY)
text(s, "Group 48  |  Aaditya Sabharwal (1024230015, 3W11)  &  Kanav Kataria (1024230085, 3W14)",
     0.8, 5.2, 12, 0.5, 18, NAVY, True)
text(s, "5th Semester B.Tech  |  Department of Computer Science & Engineering", 0.8, 5.75, 12, 0.5, 16, GRAY)

# 2 Problem
s = slide("1.1 Introduction: The Problem")
bullets(s, ["Jet engines degrade gradually over flight cycles",
            "Predictive maintenance estimates Remaining Useful Life (RUL) from telemetry",
            "Challenge: sensors also jump with altitude, Mach speed, and throttle",
            "- Flight-condition jumps often exceed lifetime wear drift",
            "- Standard ML models confuse flight changes with physical wear"],
        0.5, 1.5, 6.3, 5, 18)
image(s, FIG + "FD001_sensor_trends.png", 6.9, 2.0, 6.2, 3.5)
text(s, "Sensors drift smoothly as engines degrade under a single flight condition (FD001)", 6.9, 5.4, 6.2, 0.5, 12, GRAY)

# 3 Question & objectives
s = slide("1.1 Research Question & Objectives")
text(s, "Does operating-condition-aware normalization improve RUL accuracy and critical-failure recall "
        "across classical, regularized, ensemble, and neural models?", 0.5, 1.4, 12.3, 1.0, 21, NAVY, True)
bullets(s, ["Evaluate 5 models: Linear, Ridge (L2), Random Forest, Gradient Boosting, Neural Network (MLP)",
            "Discover flight regimes automatically with K-Means + silhouette scoring",
            "Apply per-regime z-score normalization and 10-cycle per-engine rolling features",
            "Isolate normalization vs. rolling windows via a 4-mode ablation + 5-fold GroupKFold CV",
            "Assess safety via NASA asymmetric score + maintenance-alert Sensitivity / Confusion Matrix",
            "Deploy a Streamlit fleet triage & live CSV monitoring dashboard"], 0.5, 2.6, 12.3, 4.5, 18)

# 4 Dataset
s = slide("1.2 Dataset: NASA C-MAPSS Turbofan Benchmark")
rows = [["Subset", "Train engines", "Test engines", "Conditions", "Regimes found", "Silhouette"]]
rows += [[r.dataset, r.train_engines, r.test_engines, r.conditions_in_readme, r.regimes_found_by_kmeans,
          f"{r.best_silhouette:.3f}"] for r in summ.itertuples()]
table(s, rows, 0.5, 1.5, 6.6, 2.5, 13)
bullets(s, ["Each row = 1 cycle: 3 operational settings + 21 sensors",
            "Train engines run to failure; test engines stop before failure",
            "Zero missing values; constant sensors dropped per subset",
            "Engine-level splits & GroupKFold CV prevent data leakage"], 0.5, 4.3, 6.6, 2.8, 16)
image(s, FIG + "FD002_operating_conditions.png", 7.3, 1.4, 5.7, 5.5)

# 5 Method
s = slide("1.2 Methodology: Baseline vs. Condition-Aware")
text(s, "Baseline Pipeline", 0.5, 1.35, 4, 0.45, 19, BLUE, True)
for i, t in enumerate(["Raw settings + sensors", "Global StandardScaler", "5 ML Models (LR/Ridge/RF/GB/MLP)", "Clipped RUL [0, 125]"]):
    box(s, t, 0.5 + i * 3.1, 1.9, 2.75, 0.85, BLUE)
text(s, "Condition-Aware Pipeline (Proposed)", 0.5, 3.1, 6, 0.45, 19, ORANGE, True)
for i, t in enumerate(["K-Means on 3 settings (k via silhouette)", "Per-regime Z-score normalization",
                       "10-cycle rolling mean & std (per engine)", "Same 5 ML Models → RUL"]):
    box(s, t, 0.5 + i * 3.1, 3.65, 2.75, 0.85, ORANGE)
bullets(s, ["Piecewise-linear target: RUL capped at 125 cycles (healthy plateau early in life)",
            "Ablation isolates 4 modes: Baseline, Baseline+Rolling, Regime-Only, Condition-Aware",
            "Metrics: RMSE (uncapped & capped-125), MAE, R², NASA Score, Alert Recall & Confusion Matrix (RUL ≤ 30)"],
        0.5, 4.9, 12.3, 2.2, 16)

# 6 Why conditions matter
s = slide("1.3 Why Operating Conditions Matter (FD002)")
image(s, FIG + "FD002_regime_effect.png", 0.4, 1.3, 12.5, 3.8)
bullets(s, ["Left: raw Ps30 jumps across 6 flight levels every cycle, masking engine wear",
            "Right: after regime-wise normalization, monotonic compressor degradation emerges",
            "Average |correlation| with RUL in FD002 jumped from 0.02 (raw) → 0.41 (regime-normalized)"],
        0.6, 5.3, 12, 2, 18)

# 7 Main results
s = slide("1.3 Results: Baseline vs. Condition-Aware (Test RMSE)")
image(s, FIG + "model_comparison.png", 0.3, 1.3, 7.6, 4.2)
rows = [["Model", "FD002 RMSE", "FD004 RMSE", "FD004 Recall"]]
for m in ["Linear Regression", "Ridge Regression", "Random Forest", "Gradient Boosting", "Neural Network (MLP)"]:
    r2 = res[(res.dataset == "FD002") & (res.model == m)]
    r4 = res[(res.dataset == "FD004") & (res.model == m)]
    b2, c2 = r2[r2.approach == "baseline"].RMSE.iloc[0], r2[r2.approach == "condition_aware"].RMSE.iloc[0]
    b4, c4 = r4[r4.approach == "baseline"].RMSE.iloc[0], r4[r4.approach == "condition_aware"].RMSE.iloc[0]
    rec_b = r4[r4.approach == "baseline"].alert_recall.iloc[0]
    rec_c = r4[r4.approach == "condition_aware"].alert_recall.iloc[0]
    rows.append([m.replace(" Regression", "").replace(" (MLP)", ""), f"{b2:.1f}→{c2:.1f}",
                 f"{b4:.1f}→{c4:.1f}", f"{rec_b:.0%}→{rec_c:.0%}"])
table(s, rows, 8.05, 1.4, 5.05, 2.7, 12)
bullets(s, ["Multi-condition (FD002/FD004): ALL 5 models improved",
            "Best overall on FD004: Condition-Aware MLP (27.72 RMSE, -15.3%, 86.8% Alert Recall)",
            "Capped-125 RMSE on FD002/FD004 drops to 15.6–16.7 cycles"], 8.05, 4.4, 5.05, 2.6, 14)

# 8 Ablation & CV
s = slide("1.3 Ablation Study & 5-Fold GroupKFold CV")
image(s, FIG + "ablation.png", 0.3, 1.3, 7.8, 4.3)
bullets(s, ["Ablation isolates regime normalization from rolling windows",
            "MLP on FD004: Baseline 32.73 → Baseline+Roll 30.93 → Regime-Only 28.63 → Full 27.72",
            "GB needs BOTH: regime norm removes jumps so rolling mean can denoise wear",
            "5-Fold GroupKFold CV confirms stability (e.g. FD004 Ridge 21.26±0.79 → 18.86±1.02)"],
        8.25, 1.5, 4.8, 4.8, 15.5)

# 9 Alert safety & Cross-condition
s = slide("1.3 Safety Alerts, Regime Error & Cross-Condition Transfer")
image(s, FIG + "FD004_alert_confusion.png", 0.3, 1.35, 6.4, 3.5)
image(s, FIG + "cross_condition.png", 6.8, 1.35, 6.2, 3.5)
bullets(s, ["FD004 alerts (RUL ≤ 30): Condition-aware GB cuts missed failures (9→7, 86.8% Recall) with 2.1% FAR",
            "Most predictive sensor: Ps30 (compressor outlet pressure) — aligns with HPC wear physics",
            "Honest negative result: baseline transferred better FD002→FD001 (17.5 vs 19.5) due to regime-mixed rolling std"],
        0.5, 5.15, 12.3, 2.0, 15.5)

# 10 Dashboard
s = slide("1.3 Practical Application: Streamlit Fleet Monitor")
image(s, FIG + "FD004_engine_health.png", 6.7, 1.45, 6.3, 3.8)
bullets(s, ["Overview: Fleet Maintenance Triage ranks engines (Critical/Warning/Monitor/Healthy)",
            "Engine Monitoring: RUL trajectory, regime-colored sensors & top-5 anomalous z-scores",
            "Live Inference: Upload custom engine telemetry CSV for instant RUL prediction",
            "Model Results: Interactive warning threshold slider (15–60 cycles) updates Confusion Matrix live",
            "Launch: streamlit run dashboard/app.py"], 0.5, 1.5, 6.0, 5.2, 16.5)

# 11 Conclusion
s = slide("1.4 Conclusions, Limitations & Future Work")
bullets(s, ["Condition awareness uncovers wear hidden by flight regimes (FD002 corr 0.02 → 0.41)",
            "Improved all 5 models on multi-condition subsets; Neural Network (MLP) gained -15.3% RMSE on FD004",
            "5-fold GroupKFold CV & 4-mode ablation prove gains are real and statistically grounded",
            "Limitations: simulated discrete regimes, reliance on cycle feature, single-cycle test scoring",
            "Future: sequence models (LSTM/1D-CNN), real-flight N-CMAPSS data, conformal prediction intervals"],
        0.5, 1.5, 12.3, 5, 19)

# 12 Thanks
s = slide("Thank You")
text(s, "Questions & Live Dashboard Demo", 0.5, 2.8, 12.3, 1.0, 38, NAVY, True, PP_ALIGN.CENTER)
text(s, "Group 48 — Aaditya Sabharwal (1024230015) & Kanav Kataria (1024230085)",
     0.5, 4.1, 12.3, 0.6, 20, GRAY, False, PP_ALIGN.CENTER)

prs.save("presentation.pptx")
print("saved presentation.pptx")
