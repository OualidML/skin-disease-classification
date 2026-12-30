"""Centralized English (EN) and French (FR) internationalization module.

Strict separation of UI display labels from canonical English model keys:
- `metadata_preprocessor.pkl` expects exact lowercase English strings for
  `sex` and `localization`.
- `label_encoder.pkl` expects exact lowercase diagnosis codes
  (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).
- All widget options keep canonical keys as underlying values and use helper
  functions here strictly for display formatting.
"""

from __future__ import annotations

from typing import Any

SUPPORTED_LANGUAGES = ("en", "fr")

LANGUAGE_LABELS = {
    "en": "EN",
    "fr": "FR",
}

CANONICAL_DIAGNOSIS_CODES = ("mel", "bcc", "akiec", "nv", "bkl", "vasc", "df")

CANONICAL_SEX_KEYS = ("female", "male", "unknown")

CANONICAL_LOCALIZATION_KEYS = (
    "abdomen",
    "acral",
    "back",
    "chest",
    "ear",
    "face",
    "foot",
    "genital",
    "hand",
    "lower extremity",
    "neck",
    "scalp",
    "trunk",
    "unknown",
    "upper extremity",
)

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        # Page & Language Switcher
        "page_title": "Dermälyx — Dermatological Diagnostic Assistant",
        "language_label": "🌐 Language / Langue",
        "theme_mode_label": "Appearance",
        "theme_light": "☀️ Light",
        "theme_dark": "🌙 Dark",
        "spinner_init_models": "Initializing multimodal pipelines and models...",
        "spinner_inference": "Computing multimodal inference...",
        # Brand Identity Header
        "brand_name": "Dermälyx",
        "brand_subtitle": "Multimodal Dermatological Triage & Calibrated Decision Support",
        "brand_nondiagnostic_badge": "Clinical Decision Support · Non-Diagnostic Prototype",
        "brand_logo_alt": "Dermälyx Polarized Dermoscopy AI Emblem",
        # Mandatory Clinical Glossary — Diagnostic Classes
        "dx_mel": "Melanoma",
        "dx_bcc": "Basal Cell Carcinoma",
        "dx_akiec": "Actinic Keratosis / Bowen's Disease",
        "dx_nv": "Melanocytic Nevus",
        "dx_bkl": "Benign Keratosis",
        "dx_vasc": "Vascular Lesion",
        "dx_df": "Dermatofibroma",
        # Mandatory Clinical Glossary — Risk Tiers & Badges
        "risk_malignant": "Malignant",
        "risk_precancerous": "Pre-cancerous / In-situ",
        "risk_benign": "Benign",
        "badge_malignant": "🔴 Malignant",
        "badge_precancerous": "🔴 Pre-cancerous / In-situ",
        "badge_benign": "🟢 Benign",
        # Mandatory Clinical Glossary — Patient Sex (canonical key -> display label)
        "sex_male": "Male",
        "sex_female": "Female",
        "sex_unknown": "Unknown",
        # Mandatory Clinical Glossary — Lesion Localization (canonical key -> display label)
        "loc_scalp": "Scalp",
        "loc_ear": "Ear",
        "loc_face": "Face",
        "loc_back": "Back",
        "loc_trunk": "Trunk",
        "loc_chest": "Chest",
        "loc_upper extremity": "Upper Extremity",
        "loc_abdomen": "Abdomen",
        "loc_lower extremity": "Lower Extremity",
        "loc_genital": "Genital",
        "loc_neck": "Neck",
        "loc_hand": "Hand",
        "loc_foot": "Foot",
        "loc_acral": "Acral",
        "loc_unknown": "Unknown",
        # Sidebar
        "sidebar_header": "📋 Patient Demographics & Image Input",
        "sidebar_benchmark_header": "🧪 Benchmark Case Loader",
        "sidebar_load_demo_label": "Load Case 2 (`ISIC_0024700`) — Verified Audit Case",
        "sidebar_upload_label": "Upload Lesion Image (JPEG/PNG)",
        "sidebar_age_label": "Patient Age (years)",
        "sidebar_sex_label": "Patient Sex",
        "sidebar_loc_label": "Lesion Site (Localization)",
        "sidebar_gemini_key_label": "Google AI Studio API Key (Gemma 4 Clinical Note)",
        "sidebar_about_header": "ℹ️ About This Project",
        "sidebar_about_body": (
            "**Multimodal Dermatological Assistant** fuses deep CNN image features "
            "(EfficientNetB0) with patient metadata (age, sex, site) via a calibrated "
            "joint neural network.\n\n"
            "- 📊 **Dataset Credit**: Trained and evaluated on the benchmark "
            "[HAM10000 Dataset](https://doi.org/10.7910/DVN/DBW864) (Tschandl et al., 2018).\n"
            "- 🐙 **GitHub Repository**: "
            "[OualidML/skin-disease-classification](https://github.com/OualidML/skin-disease-classification)\n"
            "- 🎯 **Probability Calibration**: Temperature-scaled logits ($T = {temp:.4f}$) "
            "for calibrated risk triage."
        ),
        "sidebar_disclaimer": (
            "⚠️ **Ethical & Clinical Disclaimer:** "
            "This application is a research prototype for decision support. "
            "It is not a certified medical device and does not replace expert "
            "dermatological examination."
        ),
        # Main Header & Tabs
        "main_title": "🔬 Automated Skin Lesion & Dermatological Disease Classification",
        "main_subtitle": "### *Multimodal Deep Learning Pipeline with Calibration & Asymmetric Safety Guard*",
        "tab_diagnostic": "🩺 Diagnostic Studio",
        "tab_library": "📚 Skin Lesion Library",
        "tab_diagnostics": "🛠️ Model Diagnostics & Calibration",
        # Tab 1: Diagnostic Studio
        "tab1_preview_header": "🖼️ Uploaded Lesion Preview",
        "tab1_metadata_summary": "**Metadata Summary:** Age: `{age}` | Sex: `{sex}` | Site: `{site}`",
        "tab1_analysis_header": "🩺 Diagnostic Analysis & Safety Triage",
        "triage_decision_prefix": "Triage Decision",
        "triage_red_decision": "FLAG FOR REVIEW (malignancy risk present)",
        "triage_red_desc": (
            "The model detected significant probability mass on malignant/pre-cancerous classes "
            "({malignant_mass:.1%} total malignant risk mass ≥ {malignant_threshold_pct}%). "
            "Immediate specialist review is required."
        ),
        "triage_green_decision": "Model confident — likely benign",
        "triage_green_desc": (
            "The model is confident ({confidence:.1%}) that this is a benign lesion. "
            "Malignant probability mass is low ({malignant_mass:.1%})."
        ),
        "triage_orange_decision": "FLAG FOR REVIEW (low confidence)",
        "triage_orange_desc": (
            "The model predicted a benign class but overall confidence is low "
            "({confidence:.1%} < {confidence_threshold:.1%}). "
            "Manual dermatological verification is recommended."
        ),
        "tab1_top_class": "**Top Predicted Class:** `{code}` — **{diagnosis}**",
        "tab1_confidence_metrics": (
            "**Model Confidence:** `{confidence:.2%}` | "
            "**Malignant Risk Mass:** `{malignant_mass:.2%}`"
        ),
        "tab1_prob_dist_header": "#### 📊 Calibrated Probability Distribution (3-Tier Risk Hierarchy)",
        "tab1_no_image_info": (
            "👈 Please upload a skin lesion image or select **Load Case 2** "
            "in the sidebar to run the analysis."
        ),
        "tab1_no_image_info_doctor": (
            "👈 Please upload a dermoscopic or clinical skin lesion image "
            "in the sidebar to run the analysis."
        ),
        "tab1_demo_missing_warning": (
            "⚠️ Benchmark demo image (`{demo_path}`) is not present locally. "
            "Please upload a lesion image (JPEG/PNG) in the sidebar."
        ),
        # Tab 1: Automated Clinical Rationale (Gemma 4 + Deterministic Fallback)
        "tab1_gemini_header": "### 🤖 Automated Clinical Rationale",
        "tab1_gemini_spinner": "Generating dermatologist clinical note via Gemma 4...",
        "tab1_note_spinner_doctor": "Generating structured clinical summary...",
        "clinical_note_system_instruction": (
            "You are a clinical dermatology AI assistant writing strictly in English. "
            "Produce exactly one concise clinical paragraph of 4 to 6 sentences for the attending dermatologist. "
            "Include ONLY the supplied data: patient demographics (age, sex, lesion site), top predicted class "
            "with its exact calibrated probability, total calibrated malignant probability mass (mel + bcc + akiec) "
            "compared against the supplied safety threshold, the safety triage status, and a brief reminder that "
            "AI decision support assists rather than replaces clinical examination. "
            "Strictly forbidden: do NOT invent symptoms, lesion size, ABCDE features, dermoscopic findings, or "
            "patient history, and do NOT alter or round away any supplied numerical values."
        ),
        "clinical_note_fallback_red": (
            "For this {age}-year-old patient (sex: {sex}) presenting with a lesion located on the {site}, "
            "the calibrated multimodal model's top predicted class is {diagnosis} ({code}) with a calibrated "
            "probability of {confidence:.2%}. Across the high-risk malignant and pre-cancerous classes "
            "(mel + bcc + akiec), the total calibrated malignant probability mass is {malignant_mass:.2%}, "
            "which meets or exceeds the {malignant_threshold:.1%} safety triage threshold. Accordingly, the "
            "asymmetric safety guard assigns the triage status: {triage_decision}. Prompt in-person specialist "
            "evaluation and dermoscopic assessment are warranted based on this elevated risk mass. This automated "
            "summary serves strictly as clinical decision support and does not replace a dermatologist's examination."
        ),
        "clinical_note_fallback_green": (
            "For this {age}-year-old patient (sex: {sex}) presenting with a lesion located on the {site}, "
            "the calibrated multimodal model's top predicted class is {diagnosis} ({code}) with a calibrated "
            "probability of {confidence:.2%}. Across the high-risk malignant and pre-cancerous classes "
            "(mel + bcc + akiec), the total calibrated malignant probability mass is {malignant_mass:.2%}, "
            "which remains below the {malignant_threshold:.1%} safety triage threshold while benign class "
            "confidence meets the {confidence_threshold:.1%} criterion. Accordingly, the asymmetric safety "
            "guard assigns the triage status: {triage_decision}. Routine clinical correlation remains advisable "
            "as indicated by standard practice. This automated summary serves strictly as clinical decision "
            "support and does not replace a dermatologist's examination."
        ),
        "clinical_note_fallback_orange": (
            "For this {age}-year-old patient (sex: {sex}) presenting with a lesion located on the {site}, "
            "the calibrated multimodal model's top predicted class is {diagnosis} ({code}) with a calibrated "
            "probability of {confidence:.2%}. Across the high-risk malignant and pre-cancerous classes "
            "(mel + bcc + akiec), the total calibrated malignant probability mass is {malignant_mass:.2%}, "
            "which is below the {malignant_threshold:.1%} safety triage threshold, but overall benign confidence "
            "falls below the {confidence_threshold:.1%} confidence criterion. Accordingly, the asymmetric safety "
            "guard assigns the triage status: {triage_decision}. Manual dermatological verification is recommended "
            "due to classification uncertainty. This automated summary serves strictly as clinical decision "
            "support and does not replace a dermatologist's examination."
        ),
        "clinical_note_caption_gemma": "ℹ️ Clinical note synthesized with Gemma 4 (`{model_name}`).",
        "clinical_note_caption_local_no_key": (
            "ℹ️ Displaying deterministic local clinical summary (configure a Google AI Studio API key "
            "in the sidebar, `.streamlit/secrets.toml`, or `GEMINI_API_KEY` to enable Gemma 4 synthesis)."
        ),
        "clinical_note_caption_local_fallback": (
            "ℹ️ Gemma 4 API was temporarily unavailable; displaying deterministic local clinical summary."
        ),
        "clinical_note_caption_local_doctor": (
            "ℹ️ Structured clinical summary generated locally from calibrated model outputs."
        ),
        "clinical_note_caption_ai_doctor": (
            "ℹ️ Structured clinical summary generated from calibrated model outputs."
        ),
        # Session 3: Daylight EHR Studio & Library UI Labels
        "viewport_title": "Dermoscopic Optical Viewport",
        "viewport_badge": "Polarized Input",
        "chip_age_label": "Age",
        "chip_age_value": "{age} yrs",
        "chip_sex_label": "Sex",
        "chip_site_label": "Anatomical Site",
        "empty_studio_title": "Ready for Dermatological Triage",
        "empty_studio_hint": (
            "Supported formats: JPEG, PNG · Multimodal analysis combines visual features "
            "with patient demographics."
        ),
        "triage_metric_malignant_mass": "Malignant Mass: {malignant_mass:.1%}",
        "triage_metric_confidence": "Confidence: {confidence:.1%}",
        "kpi_top_class_label": "Top Predicted Class",
        "kpi_confidence_label": "Model Confidence",
        "kpi_confidence_sub": "Calibrated top-class probability",
        "kpi_malignant_mass_label": "Malignant Risk Mass",
        "kpi_malignant_above": "≥ {threshold_pct}% safety threshold (mel + bcc + akiec)",
        "kpi_malignant_below": "< {threshold_pct}% safety threshold (mel + bcc + akiec)",
        "prob_section_title": "Calibrated 7-Class Probability Distribution",
        "prob_section_sub": (
            "Sorted descending across the unified 3-tier clinical risk hierarchy"
        ),
        "clinical_note_card_title": "Automated Clinical Rationale",
        "clinical_note_card_badge": "EHR Summary",
        # Tab 2: Skin Lesion Library
        "tab2_header": "📚 Clinical Taxonomy & Risk Classification Library",
        "tab2_intro": (
            "This library defines the 7 dermatological classes from the HAM10000 dataset, "
            "structured under a unified **3-Tier Risk Hierarchy** for safety triage:"
        ),
        "tab2_tier1_badge": "Tier 1 · High Risk",
        "tab2_tier1_title": "Malignant & Pre-Cancerous Lesions",
        "tab2_tier1_header": "### 🔴 Tier 1: High Risk — Malignant & Pre-Cancerous Lesions",
        "tab2_tier1_desc": (
            "These conditions require urgent dermatological evaluation and biopsy. "
            "Any probability mass assigned to these classes contributes directly to the primary "
            "≥ {malignant_threshold_pct}% safety triage threshold."
        ),
        "tab2_mel_subtitle": "**Malignant Skin Cancer**",
        "tab2_mel_desc": (
            "Aggressive skin cancer arising from melanocytes. "
            "Requires immediate surgical excision and staging."
        ),
        "tab2_bcc_subtitle": "**Malignant Skin Cancer**",
        "tab2_bcc_desc": (
            "Common non-melanoma skin cancer originating from basal cells. "
            "Locally invasive with low metastasis risk."
        ),
        "tab2_akiec_subtitle": "**Pre-cancerous / In-situ**",
        "tab2_akiec_desc": (
            "Dysplastic keratinocyte lesion induced by UV radiation. High risk of malignant "
            "transformation into invasive SCC; included in primary malignant triage mass."
        ),
        "tab2_tier2_badge": "Tier 2 · Moderate Risk",
        "tab2_tier2_title": "Low-Confidence Review Required",
        "tab2_tier2_header": "### 🟡 Tier 2: Moderate Risk — Review Required",
        "tab2_tier2_desc": (
            "Lesions predicted as benign but where the model's calibrated confidence is below "
            "**{confidence_threshold_pct}%**. Manual specialist review is recommended due to "
            "classification uncertainty."
        ),
        "tab2_tier3_badge": "Tier 3 · Low Risk",
        "tab2_tier3_title": "Benign Dermatological Conditions",
        "tab2_tier3_header": "### 🟢 Tier 3: Low Risk — Benign Conditions",
        "tab2_tier3_desc": (
            "Non-cancerous skin conditions. Triaged as safe only when model confidence is "
            "≥ {confidence_threshold_pct}% and total malignant mass is "
            "< {malignant_threshold_pct}%."
        ),
        "tab2_nv_subtitle": "**Benign Mole**",
        "tab2_nv_desc": "Common benign proliferation of melanocytes.",
        "tab2_bkl_subtitle": "**Benign Keratosis-like Lesion**",
        "tab2_bkl_desc": (
            "Includes seborrheic keratoses, solar lentigines, and lichen planus-like keratoses."
        ),
        "tab2_vasc_subtitle": "**Benign Vascular Anomaly**",
        "tab2_vasc_desc": "Cherry angiomas, angiokeratomas, and pyogenic granulomas.",
        "tab2_df_subtitle": "**Benign Fibrous Nodule**",
        "tab2_df_desc": "Benign dermal nodule common on extremities.",
        # Tab 3: Model Diagnostics & Calibration
        "tab3_header": "🛠️ Model Performance, Calibration & Diagnostic Benchmarks",
        "tab3_intro": (
            "Quantitative performance evaluation and calibration analysis for the "
            "Multimodal Joint Fusion Model (EfficientNetB0 + Patient Metadata)."
        ),
        "tab3_calib_temp": "**Optimal Calibration Temperature ($T$):** `{temp:.6f}`",
        "tab3_logit_check": "**Logit Reconstitution Check:** `{status}`",
        "tab3_kpi_temp_label": "Optimal Calibration Temperature (T)",
        "tab3_kpi_temp_sub": "Loaded dynamically from calibration_temperature.pkl",
        "tab3_kpi_logit_label": "Logit Reconstitution Integrity",
        "tab3_kpi_logit_sub": "Max absolute softmax reconstruction delta",
        "sanity_passed": "PASSED (Max Diff: {max_diff:.8f})",
        "sanity_failed": "FAILED (Max Diff: {max_diff:.8f})",
        "tab3_val_metrics_header": "#### 📈 Overall Validation Performance Metrics",
        "tab3_col_metric": "Metric",
        "tab3_col_fusion_model": "Fusion Model",
        "metric_accuracy": "Accuracy",
        "metric_balanced_accuracy": "Balanced Accuracy",
        "metric_macro_recall": "Macro Recall",
        "metric_macro_precision": "Macro Precision",
        "metric_macro_f1": "Macro F1-Score",
        "tab3_tradeoff_header": "#### 📊 Confidence-Threshold Trade-off Table",
        "tab3_col_threshold": "Threshold",
        "tab3_col_coverage": "Coverage",
        "tab3_col_retained_accuracy": "Retained Accuracy",
        "tab3_col_retained_recall": "Retained Recall",
        "tab3_primary_gallery_header": "### 🏆 Primary Evaluation Comparison Gallery (Model Narrative)",
        "tab3_primary_gallery_desc": (
            "These six core visual charts articulate the primary findings of the study: "
            "multimodal architecture comparison, per-class sensitivity gains, probability "
            "calibration, and safety trade-offs."
        ),
        "plot_primary_1": "1. Overall Performance Across Architectures (RF vs CNN vs Fusion)",
        "plot_primary_2": "2. Per-Class Sensitivity (Recall) — Where Multimodal Fusion Helps Most",
        "plot_primary_3": "3. Calibration Reliability Diagram — Before vs. After Temperature Scaling",
        "plot_primary_4": "4. Confidence Thresholding — Coverage vs. Reliability Trade-off",
        "plot_primary_5": "5. Confusion Matrix — Calibrated Multimodal Fusion Model",
        "plot_primary_6": "6. Normalized Confusion Matrices — All 3 Models Side-by-Side",
        "tab3_chart_missing": "⚠️ Primary Chart Missing: `{fname}` in `{plots_dir}`",
        "tab3_secondary_expander": (
            "🔍 Secondary Visuals: Training Curves & Individual Baseline Confusion Matrices"
        ),
        "tab3_secondary_desc": (
            "Detailed training convergence plots, dataset distribution, and individual "
            "baseline confusion matrices."
        ),
        "plot_secondary_1": "Figure S1: Class & Malignancy Risk Distribution (HAM10000)",
        "plot_secondary_2": "Figure S2: Sample Lesion Images Per Diagnosis Class",
        "plot_secondary_3": "Figure S3: EfficientNetB0 Training & Validation Loss/Accuracy",
        "plot_secondary_4": "Figure S4: Joint Fusion Model Training & Validation Loss/Accuracy",
        "plot_secondary_5": "Figure S5: Confusion Matrix — Standalone CNN (Images Only)",
        "plot_secondary_6": "Figure S6: Confusion Matrix — Random Forest (Metadata Only)",
        "plot_secondary_7": "Figure S7: Confusion Matrix — XGBoost (Metadata Only)",
        # Hidden Admin Gate (rendered only when ?admin=true or authenticated)
        "admin_gate_title": "Restricted Session Access",
        "admin_password_label": "Access Passphrase",
        "admin_password_placeholder": "Enter credentials...",
        "admin_unlock_button": "Authenticate",
        "admin_invalid_password": "Authentication failed. Please verify your credentials.",
        "admin_active_badge": "🔓 Elevated Diagnostics Session Active",
        "admin_lock_button": "🔒 Lock / Exit Admin",
    },
    "fr": {
        # Page & Language Switcher
        "page_title": "Dermälyx — Assistant de Diagnostic Dermatologique",
        "language_label": "🌐 Language / Langue",
        "theme_mode_label": "Apparence",
        "theme_light": "☀️ Clair",
        "theme_dark": "🌙 Sombre",
        "spinner_init_models": "Initialisation des pipelines multimodaux et des modèles...",
        "spinner_inference": "Calcul de l'inférence multimodale...",
        # Brand Identity Header
        "brand_name": "Dermälyx",
        "brand_subtitle": "Triage Dermatologique Multimodal & Aide à la Décision Calibrée",
        "brand_nondiagnostic_badge": "Aide à la Décision Clinique · Prototype Non Diagnostique",
        "brand_logo_alt": "Emblème IA de Dermoscopie Polarisée Dermälyx",
        # Mandatory Clinical Glossary — Diagnostic Classes
        "dx_mel": "Mélanome",
        "dx_bcc": "Carcinome basocellulaire",
        "dx_akiec": "Kératose actinique / Maladie de Bowen",
        "dx_nv": "Nævus mélanocytaire",
        "dx_bkl": "Kératose bénigne",
        "dx_vasc": "Lésion vasculaire",
        "dx_df": "Dermatofibrome",
        # Mandatory Clinical Glossary — Risk Tiers & Badges
        "risk_malignant": "Malin",
        "risk_precancerous": "Précancéreux / In situ",
        "risk_benign": "Bénin",
        "badge_malignant": "🔴 Malin",
        "badge_precancerous": "🔴 Précancéreux / In situ",
        "badge_benign": "🟢 Bénin",
        # Mandatory Clinical Glossary — Patient Sex (canonical key -> display label)
        "sex_male": "Homme",
        "sex_female": "Femme",
        "sex_unknown": "Inconnu",
        # Mandatory Clinical Glossary — Lesion Localization (canonical key -> display label)
        "loc_scalp": "Cuir chevelu",
        "loc_ear": "Oreille",
        "loc_face": "Visage",
        "loc_back": "Dos",
        "loc_trunk": "Tronc",
        "loc_chest": "Thorax / Poitrine",
        "loc_upper extremity": "Membre supérieur",
        "loc_abdomen": "Abdomen",
        "loc_lower extremity": "Membre inférieur",
        "loc_genital": "Zone génitale",
        "loc_neck": "Cou",
        "loc_hand": "Main",
        "loc_foot": "Pied",
        "loc_acral": "Zone acrale (paumes / plantes)",
        "loc_unknown": "Inconnue",
        # Sidebar
        "sidebar_header": "📋 Données du patient et image de la lésion",
        "sidebar_benchmark_header": "🧪 Chargement d'un cas de référence",
        "sidebar_load_demo_label": "Charger le cas 2 (`ISIC_0024700`) — Cas d'audit vérifié",
        "sidebar_upload_label": "Téléverser une image de lésion (JPEG/PNG)",
        "sidebar_age_label": "Âge du patient (ans)",
        "sidebar_sex_label": "Sexe du patient",
        "sidebar_loc_label": "Localisation de la lésion",
        "sidebar_gemini_key_label": "Clé API Google AI Studio (Note clinique Gemma 4)",
        "sidebar_about_header": "ℹ️ À propos de ce projet",
        "sidebar_about_body": (
            "**Assistant Dermatologique Multimodal** fusionne des caractéristiques visuelles "
            "extraites par CNN profond (EfficientNetB0) avec les métadonnées cliniques du patient "
            "(âge, sexe, localisation) via un réseau de neurones conjoint calibré.\n\n"
            "- 📊 **Jeu de données** : Entraîné et évalué sur le jeu de référence "
            "[HAM10000](https://doi.org/10.7910/DVN/DBW864) (Tschandl et al., 2018).\n"
            "- 🐙 **Dépôt GitHub** : "
            "[OualidML/skin-disease-classification](https://github.com/OualidML/skin-disease-classification)\n"
            "- 🎯 **Calibration probabiliste** : Logits recalibrés par température ($T = {temp:.4f}$) "
            "pour un triage de risque calibré."
        ),
        "sidebar_disclaimer": (
            "⚠️ **Avertissement éthique et clinique :** "
            "Cette application est un prototype de recherche destiné à l'aide à la décision. "
            "Elle ne constitue pas un dispositif médical certifié et ne remplace pas un examen "
            "dermatologique spécialisé."
        ),
        # Main Header & Tabs
        "main_title": "🔬 Classification Automatisée des Lésions Cutanées et Maladies Dermatologiques",
        "main_subtitle": "### *Pipeline d'apprentissage profond multimodal avec calibration et garde-fou asymétrique de sécurité*",
        "tab_diagnostic": "🩺 Studio de diagnostic",
        "tab_library": "📚 Bibliothèque des lésions cutanées",
        "tab_diagnostics": "🛠️ Diagnostics du modèle et calibration",
        # Tab 1: Diagnostic Studio
        "tab1_preview_header": "🖼️ Aperçu de la lésion téléversée",
        "tab1_metadata_summary": "**Résumé des métadonnées :** Âge : `{age}` | Sexe : `{sex}` | Localisation : `{site}`",
        "tab1_analysis_header": "🩺 Analyse diagnostique et triage de sécurité",
        "triage_decision_prefix": "Décision de triage",
        "triage_red_decision": "À CONTRÔLER (risque de malignité présent)",
        "triage_red_desc": (
            "Le modèle a détecté une masse de probabilité significative sur les classes malignes "
            "ou précancéreuses ({malignant_mass:.1%} de masse de risque malin ≥ {malignant_threshold_pct}%). "
            "Une évaluation spécialisée immédiate est requise."
        ),
        "triage_green_decision": "Modèle confiant — probablement bénin",
        "triage_green_desc": (
            "Le modèle est confiant ({confidence:.1%}) quant au caractère bénin de cette lésion. "
            "La masse de probabilité maligne est faible ({malignant_mass:.1%})."
        ),
        "triage_orange_decision": "À CONTRÔLER (faible confiance)",
        "triage_orange_desc": (
            "Le modèle a prédit une classe bénigne mais la confiance globale est insuffisante "
            "({confidence:.1%} < {confidence_threshold:.1%}). "
            "Une vérification dermatologique manuelle est recommandée."
        ),
        "tab1_top_class": "**Classe principale prédite :** `{code}` — **{diagnosis}**",
        "tab1_confidence_metrics": (
            "**Confiance du modèle :** `{confidence:.2%}` | "
            "**Masse de risque malin :** `{malignant_mass:.2%}`"
        ),
        "tab1_prob_dist_header": "#### 📊 Distribution des probabilités calibrées (hiérarchie de risque à 3 niveaux)",
        "tab1_no_image_info": (
            "👈 Veuillez téléverser une image de lésion cutanée ou cocher **Charger le cas 2** "
            "dans la barre latérale pour lancer l'analyse."
        ),
        "tab1_no_image_info_doctor": (
            "👈 Veuillez téléverser une image dermoscopique ou clinique de la lésion "
            "dans la barre latérale pour lancer l'analyse."
        ),
        "tab1_demo_missing_warning": (
            "⚠️ L'image de démonstration (`{demo_path}`) n'est pas présente localement. "
            "Veuillez téléverser une image de lésion (JPEG/PNG) dans la barre latérale."
        ),
        # Tab 1: Automated Clinical Rationale (Gemma 4 + Deterministic Fallback)
        "tab1_gemini_header": "### 🤖 Synthèse clinique automatisée",
        "tab1_gemini_spinner": "Génération de la note clinique dermatologique via Gemma 4...",
        "tab1_note_spinner_doctor": "Génération de la synthèse clinique structurée...",
        "clinical_note_system_instruction": (
            "Vous êtes un assistant clinique en dermatologie rédigeant strictement en français médical formel. "
            "Produisez exactement un seul paragraphe clinique concis de 4 à 6 phrases destiné au dermatologue. "
            "Incluez UNIQUEMENT les données fournies : données démographiques du patient (âge, sexe, localisation "
            "de la lésion), classe principale prédite avec sa probabilité calibrée exacte, masse totale calibrée "
            "de malignité (mel + bcc + akiec) comparée au seuil de sécurité fourni, décision de triage de sécurité "
            "et un bref rappel que l'IA assiste sans remplacer l'examen clinique. "
            "Strictement interdit : n'inventez aucun symptôme, taille de lésion, critère ABCDE, signe dermoscopique "
            "ou antécédent médical, et ne modifiez aucune valeur numérique fournie."
        ),
        "clinical_note_fallback_red": (
            "Pour ce cas ({age} ans, sexe : {sex}) présentant une lésion située sur la localisation « {site} », "
            "la classe principale prédite par le modèle multimodal calibré est « {diagnosis} » ({code}) avec une "
            "probabilité calibrée de {confidence:.2%}. Sur l'ensemble des classes malignes et précancéreuses "
            "(mel + bcc + akiec), la masse de probabilité maligne calibrée totale atteint {malignant_mass:.2%}, "
            "ce qui atteint ou dépasse le seuil de triage de sécurité de {malignant_threshold:.1%}. En conséquence, "
            "le garde-fou asymétrique attribue le statut de triage : {triage_decision}. Une évaluation spécialisée "
            "en présentiel avec examen dermoscopique est requise au vu de ce niveau de risque. Cette synthèse "
            "automatisée constitue strictement une aide à la décision clinique et ne remplace pas un examen dermatologique."
        ),
        "clinical_note_fallback_green": (
            "Pour ce cas ({age} ans, sexe : {sex}) présentant une lésion située sur la localisation « {site} », "
            "la classe principale prédite par le modèle multimodal calibré est « {diagnosis} » ({code}) avec une "
            "probabilité calibrée de {confidence:.2%}. Sur l'ensemble des classes malignes et précancéreuses "
            "(mel + bcc + akiec), la masse de probabilité maligne calibrée totale s'élève à {malignant_mass:.2%}, "
            "ce qui reste inférieur au seuil de triage de sécurité de {malignant_threshold:.1%}, tandis que la "
            "confiance sur la classe bénigne atteint le critère de {confidence_threshold:.1%}. En conséquence, le "
            "garde-fou asymétrique attribue le statut de triage : {triage_decision}. Une corrélation clinique "
            "habituelle demeure conseillée selon la pratique courante. Cette synthèse automatisée constitue "
            "strictement une aide à la décision clinique et ne remplace pas un examen dermatologique."
        ),
        "clinical_note_fallback_orange": (
            "Pour ce cas ({age} ans, sexe : {sex}) présentant une lésion située sur la localisation « {site} », "
            "la classe principale prédite par le modèle multimodal calibré est « {diagnosis} » ({code}) avec une "
            "probabilité calibrée de {confidence:.2%}. Sur l'ensemble des classes malignes et précancéreuses "
            "(mel + bcc + akiec), la masse de probabilité maligne calibrée totale est de {malignant_mass:.2%}, "
            "inférieure au seuil de triage de sécurité de {malignant_threshold:.1%}, mais la confiance globale sur "
            "la classe bénigne reste inférieure au critère de {confidence_threshold:.1%}. En conséquence, le "
            "garde-fou asymétrique attribue le statut de triage : {triage_decision}. Une vérification dermatologique "
            "manuelle est recommandée en raison de l'incertitude de classification. Cette synthèse automatisée "
            "constitue strictement une aide à la décision clinique et ne remplace pas un examen dermatologique."
        ),
        "clinical_note_caption_gemma": "ℹ️ Note clinique générée avec Gemma 4 (`{model_name}`).",
        "clinical_note_caption_local_no_key": (
            "ℹ️ Synthèse clinique locale déterministe affichée (renseignez une clé API Google AI Studio "
            "dans la barre latérale, `.streamlit/secrets.toml` ou `GEMINI_API_KEY` pour activer Gemma 4)."
        ),
        "clinical_note_caption_local_fallback": (
            "ℹ️ L'API Gemma 4 était temporairement indisponible ; affichage de la synthèse clinique locale déterministe."
        ),
        "clinical_note_caption_local_doctor": (
            "ℹ️ Synthèse clinique structurée générée localement à partir des sorties calibrées du modèle."
        ),
        "clinical_note_caption_ai_doctor": (
            "ℹ️ Synthèse clinique structurée générée à partir des sorties calibrées du modèle."
        ),
        # Session 3: Daylight EHR Studio & Library UI Labels
        "viewport_title": "Fenêtre optique dermoscopique",
        "viewport_badge": "Entrée polarisée",
        "chip_age_label": "Âge",
        "chip_age_value": "{age} ans",
        "chip_sex_label": "Sexe",
        "chip_site_label": "Site anatomique",
        "empty_studio_title": "Prêt pour le triage dermatologique",
        "empty_studio_hint": (
            "Formats pris en charge : JPEG, PNG · L'analyse multimodale combine les caractéristiques "
            "visuelles et les données cliniques."
        ),
        "triage_metric_malignant_mass": "Masse maligne : {malignant_mass:.1%}",
        "triage_metric_confidence": "Confiance : {confidence:.1%}",
        "kpi_top_class_label": "Classe principale prédite",
        "kpi_confidence_label": "Confiance du modèle",
        "kpi_confidence_sub": "Probabilité calibrée principale",
        "kpi_malignant_mass_label": "Masse de risque malin",
        "kpi_malignant_above": "≥ {threshold_pct}% seuil de sécurité (mel + bcc + akiec)",
        "kpi_malignant_below": "< {threshold_pct}% seuil de sécurité (mel + bcc + akiec)",
        "prob_section_title": "Distribution calibrée sur 7 classes",
        "prob_section_sub": (
            "Classée par ordre décroissant selon la hiérarchie clinique de risque à 3 niveaux"
        ),
        "clinical_note_card_title": "Synthèse clinique automatisée",
        "clinical_note_card_badge": "Note EHR",
        # Tab 2: Skin Lesion Library
        "tab2_header": "📚 Taxonomie clinique et bibliothèque de classification des risques",
        "tab2_intro": (
            "Cette bibliothèque définit les 7 classes dermatologiques du jeu de données HAM10000, "
            "structurées selon une **hiérarchie de risque unifiée à 3 niveaux** pour le triage de sécurité :"
        ),
        "tab2_tier1_badge": "Niveau 1 · Risque élevé",
        "tab2_tier1_title": "Lésions malignes et précancéreuses",
        "tab2_tier1_header": "### 🔴 Niveau 1 : Risque élevé — Lésions malignes et précancéreuses",
        "tab2_tier1_desc": (
            "Ces affections nécessitent une évaluation dermatologique urgente et une biopsie. "
            "Toute masse de probabilité attribuée à ces classes contribue directement au seuil primaire "
            "de triage de sécurité ≥ {malignant_threshold_pct}%."
        ),
        "tab2_mel_subtitle": "**Cancer cutané malin**",
        "tab2_mel_desc": (
            "Cancer cutané agressif issu des mélanocytes. "
            "Nécessite une exérèse chirurgicale immédiate et un bilan d'extension."
        ),
        "tab2_bcc_subtitle": "**Cancer cutané malin**",
        "tab2_bcc_desc": (
            "Cancer cutané non mélanocytaire fréquent issu des cellules basales. "
            "Localement invasif avec un faible risque métastatique."
        ),
        "tab2_akiec_subtitle": "**Précancéreux / In situ**",
        "tab2_akiec_desc": (
            "Lésion kératinocytaire dysplasique induite par les UV. Risque élevé de transformation "
            "en carcinome épidermoïde invasif ; incluse dans la masse primaire de triage malin."
        ),
        "tab2_tier2_badge": "Niveau 2 · Risque modéré",
        "tab2_tier2_title": "Vérification requise (faible confiance)",
        "tab2_tier2_header": "### 🟡 Niveau 2 : Risque modéré — Vérification requise",
        "tab2_tier2_desc": (
            "Lésions prédites comme bénignes mais dont la confiance calibrée du modèle est inférieure à "
            "**{confidence_threshold_pct}%**. Un examen par un spécialiste est recommandé en raison "
            "de l'incertitude de classification."
        ),
        "tab2_tier3_badge": "Niveau 3 · Risque faible",
        "tab2_tier3_title": "Affections dermatologiques bénignes",
        "tab2_tier3_header": "### 🟢 Niveau 3 : Risque faible — Affections bénignes",
        "tab2_tier3_desc": (
            "Affections cutanées non cancéreuses. Classées à faible risque uniquement lorsque la "
            "confiance du modèle est ≥ {confidence_threshold_pct}% et que la masse maligne totale "
            "est < {malignant_threshold_pct}%."
        ),
        "tab2_nv_subtitle": "**Grain de beauté bénin**",
        "tab2_nv_desc": "Prolifération bénigne fréquente de mélanocytes.",
        "tab2_bkl_subtitle": "**Lésion bénigne de type kératosique**",
        "tab2_bkl_desc": (
            "Inclut les kératoses séborrhéiques, les lentigos solaires et les kératoses lichénoïdes."
        ),
        "tab2_vasc_subtitle": "**Anomalie vasculaire bénigne**",
        "tab2_vasc_desc": "Angiomes rubis, angiokératomes et granulomes pyogéniques.",
        "tab2_df_subtitle": "**Nodule fibreux bénin**",
        "tab2_df_desc": "Nodule dermique bénin fréquent sur les extrémités.",
        # Tab 3: Model Diagnostics & Calibration
        "tab3_header": "🛠️ Performances du modèle, calibration et repères diagnostiques",
        "tab3_intro": (
            "Évaluation quantitative des performances et analyse de calibration du "
            "modèle de fusion conjointe multimodale (EfficientNetB0 + métadonnées du patient)."
        ),
        "tab3_calib_temp": "**Température de calibration optimale ($T$) :** `{temp:.6f}`",
        "tab3_logit_check": "**Contrôle de reconstitution des logits :** `{status}`",
        "tab3_kpi_temp_label": "Température de calibration optimale (T)",
        "tab3_kpi_temp_sub": "Chargée dynamiquement depuis calibration_temperature.pkl",
        "tab3_kpi_logit_label": "Intégrité de reconstitution des logits",
        "tab3_kpi_logit_sub": "Écart maximal absolu de reconstruction softmax",
        "sanity_passed": "RÉUSSI (Écart max : {max_diff:.8f})",
        "sanity_failed": "ÉCHEC (Écart max : {max_diff:.8f})",
        "tab3_val_metrics_header": "#### 📈 Métriques globales de performance en validation",
        "tab3_col_metric": "Métrique",
        "tab3_col_fusion_model": "Modèle de fusion",
        "metric_accuracy": "Exactitude",
        "metric_balanced_accuracy": "Exactitude équilibrée",
        "metric_macro_recall": "Rappel macro",
        "metric_macro_precision": "Précision macro",
        "metric_macro_f1": "Score F1 macro",
        "tab3_tradeoff_header": "#### 📊 Tableau de compromis seuil de confiance / couverture",
        "tab3_col_threshold": "Seuil",
        "tab3_col_coverage": "Couverture",
        "tab3_col_retained_accuracy": "Exactitude retenue",
        "tab3_col_retained_recall": "Rappel retenu",
        "tab3_primary_gallery_header": "### 🏆 Galerie principale d'évaluation comparative",
        "tab3_primary_gallery_desc": (
            "Ces six graphiques principaux résument les conclusions majeures de l'étude : "
            "comparaison d'architectures multimodales, gains de sensibilité par classe, "
            "calibration probabiliste et compromis de sécurité."
        ),
        "plot_primary_1": "1. Performances globales selon l'architecture (RF vs CNN vs Fusion)",
        "plot_primary_2": "2. Sensibilité par classe (rappel) — Apport principal de la fusion multimodale",
        "plot_primary_3": "3. Diagramme de fiabilité de calibration — Avant et après mise à l'échelle par température",
        "plot_primary_4": "4. Seuillage de confiance — Compromis couverture / fiabilité",
        "plot_primary_5": "5. Matrice de confusion — Modèle de fusion multimodale calibré",
        "plot_primary_6": "6. Matrices de confusion normalisées — Comparaison des 3 modèles côte à côte",
        "tab3_chart_missing": "⚠️ Graphique principal manquant : `{fname}` dans `{plots_dir}`",
        "tab3_secondary_expander": (
            "🔍 Visuels secondaires : courbes d'entraînement et matrices de confusion des modèles de référence"
        ),
        "tab3_secondary_desc": (
            "Courbes détaillées de convergence d'entraînement, distribution du jeu de données "
            "et matrices de confusion individuelles des modèles de référence."
        ),
        "plot_secondary_1": "Figure S1 : Distribution des classes et du risque de malignité (HAM10000)",
        "plot_secondary_2": "Figure S2 : Exemples d'images de lésions par classe diagnostique",
        "plot_secondary_3": "Figure S3 : Perte et exactitude d'entraînement/validation — EfficientNetB0",
        "plot_secondary_4": "Figure S4 : Perte et exactitude d'entraînement/validation — Modèle de fusion conjointe",
        "plot_secondary_5": "Figure S5 : Matrice de confusion — CNN autonome (images uniquement)",
        "plot_secondary_6": "Figure S6 : Matrice de confusion — Forêt aléatoire (métadonnées uniquement)",
        "plot_secondary_7": "Figure S7 : Matrice de confusion — XGBoost (métadonnées uniquement)",
        # Hidden Admin Gate (rendered only when ?admin=true or authenticated)
        "admin_gate_title": "Accès de session restreint",
        "admin_password_label": "Phrase de passe d'accès",
        "admin_password_placeholder": "Saisir les identifiants...",
        "admin_unlock_button": "S'authentifier",
        "admin_invalid_password": "Échec de l'authentification. Veuillez vérifier vos identifiants.",
        "admin_active_badge": "🔓 Session de diagnostics avancés active",
        "admin_lock_button": "🔒 Verrouiller / Quitter le mode Admin",
    },
}


def t(key: str, lang: str = "en", **kwargs: Any) -> str:
    """Look up a translated string by key and language, formatting placeholders if provided."""
    resolved_lang = lang if lang in TRANSLATIONS else "en"
    template = TRANSLATIONS[resolved_lang][key]
    if kwargs:
        return template.format(**kwargs)
    return template


def get_diagnosis_label(code: str, lang: str = "en") -> str:
    """Return the localized clinical diagnosis name for a canonical class code."""
    return t(f"dx_{code}", lang)


def get_risk_badge(code: str, lang: str = "en") -> str:
    """Return the localized risk tier badge for a canonical class code."""
    if code in ("mel", "bcc"):
        return t("badge_malignant", lang)
    if code == "akiec":
        return t("badge_precancerous", lang)
    return t("badge_benign", lang)


def get_sex_label(canonical_key: str, lang: str = "en") -> str:
    """Format a canonical lowercase English sex key for UI display."""
    key = f"sex_{canonical_key}"
    if key in TRANSLATIONS.get(lang, TRANSLATIONS["en"]):
        return t(key, lang)
    return canonical_key.title()


def get_localization_label(canonical_key: str, lang: str = "en") -> str:
    """Format a canonical lowercase English localization key for UI display."""
    key = f"loc_{canonical_key}"
    if key in TRANSLATIONS.get(lang, TRANSLATIONS["en"]):
        return t(key, lang)
    return canonical_key.title()


def get_sex_label_to_canonical_map(lang: str = "en") -> dict[str, str]:
    """Return reverse lookup mapping localized UI sex labels back to canonical English keys."""
    return {get_sex_label(k, lang): k for k in CANONICAL_SEX_KEYS}


def get_localization_label_to_canonical_map(lang: str = "en") -> dict[str, str]:
    """Return reverse lookup mapping localized UI localization labels back to canonical English keys."""
    return {get_localization_label(k, lang): k for k in CANONICAL_LOCALIZATION_KEYS}
