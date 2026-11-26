import hashlib
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image

# Set Keras backend to tensorflow before importing Keras
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras

# Suppress Keras/TF logs
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

from i18n import (
    LANGUAGE_LABELS,
    SUPPORTED_LANGUAGES,
    get_diagnosis_label,
    get_localization_label,
    get_risk_badge,
    get_sex_label,
    t,
)

# Reconfigure stdout for Windows terminal compatibility
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Unified 3-Tier Risk Hierarchy & Clinical Safety Triage Thresholds (canonical)
MALIGNANT_CLASSES = ["mel", "bcc", "akiec"]
MALIGNANT_MASS_THRESHOLD = 0.15
BENIGN_CONFIDENCE_THRESHOLD = 0.80

# Gemma 4 clinical summary model fallback chain (primary -> secondary)
CLINICAL_SUMMARY_MODELS = (
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
)


def resolve_gemini_api_key(sidebar_value: str | None = None) -> str:
    """Resolve Gemini API key as an opaque string with strict precedence:
    1. Sidebar text input
    2. st.secrets.get("GEMINI_API_KEY")
    3. os.getenv("GEMINI_API_KEY")
    """
    if isinstance(sidebar_value, str) and sidebar_value.strip():
        return sidebar_value.strip()

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()
    except Exception:
        pass

    env_key = os.getenv("GEMINI_API_KEY")
    if isinstance(env_key, str) and env_key.strip():
        return env_key.strip()

    return ""


def build_deterministic_clinical_note(
    *,
    age: int | float,
    sex_raw: str,
    loc_raw: str,
    predicted_class_code: str,
    confidence: float,
    malignant_mass: float,
    triage_status: str,
    triage_decision: str,
    lang: str = "en",
) -> str:
    """Build a deterministic 5-sentence dermatologist paragraph in EN or FR using exact values."""
    fallback_key = (
        f"clinical_note_fallback_{triage_status}"
        if triage_status in ("red", "green", "orange")
        else "clinical_note_fallback_orange"
    )
    return t(
        fallback_key,
        lang,
        age=int(age),
        sex=get_sex_label(sex_raw, lang),
        site=get_localization_label(loc_raw, lang),
        diagnosis=get_diagnosis_label(predicted_class_code, lang),
        code=predicted_class_code,
        confidence=confidence,
        malignant_mass=malignant_mass,
        malignant_threshold=MALIGNANT_MASS_THRESHOLD,
        confidence_threshold=BENIGN_CONFIDENCE_THRESHOLD,
        triage_decision=triage_decision,
    )


def generate_clinical_note(
    *,
    api_key: str,
    age: int | float,
    sex_raw: str,
    loc_raw: str,
    predicted_class_code: str,
    confidence: float,
    malignant_mass: float,
    triage_status: str,
    triage_decision: str,
    lang: str = "en",
) -> tuple[str, str]:
    """Generate a clinical dermatologist note using Gemma 4 via google-genai SDK.

    Fallback chain:
    1. gemma-4-26b-a4b-it (primary)
    2. gemma-4-31b-it (secondary on error/429/500/timeout)
    3. Deterministic local clinical paragraph (no-crash guarantee)

    Returns:
        (note_text, source_tag) where source_tag is one of:
        "gemma-4-26b-a4b-it", "gemma-4-31b-it", "local_no_key", or "local_api_fallback".
    """
    if not api_key:
        return (
            build_deterministic_clinical_note(
                age=age,
                sex_raw=sex_raw,
                loc_raw=loc_raw,
                predicted_class_code=predicted_class_code,
                confidence=confidence,
                malignant_mass=malignant_mass,
                triage_status=triage_status,
                triage_decision=triage_decision,
                lang=lang,
            ),
            "local_no_key",
        )

    system_instruction = t("clinical_note_system_instruction", lang)
    user_prompt = (
        f"Patient Age: {int(age)} years\n"
        f"Patient Sex: {get_sex_label(sex_raw, lang)}\n"
        f"Lesion Site: {get_localization_label(loc_raw, lang)}\n"
        f"Top Predicted Class: {get_diagnosis_label(predicted_class_code, lang)} ({predicted_class_code})\n"
        f"Top Class Calibrated Probability: {confidence:.2%}\n"
        f"Total Calibrated Malignant Mass (mel + bcc + akiec): {malignant_mass:.2%}\n"
        f"Safety Triage Malignant Threshold: {MALIGNANT_MASS_THRESHOLD:.1%}\n"
        f"Safety Triage Decision: {triage_decision}\n"
    )

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta", timeout=15_000),
        )
    except Exception:
        return (
            build_deterministic_clinical_note(
                age=age,
                sex_raw=sex_raw,
                loc_raw=loc_raw,
                predicted_class_code=predicted_class_code,
                confidence=confidence,
                malignant_mass=malignant_mass,
                triage_status=triage_status,
                triage_decision=triage_decision,
                lang=lang,
            ),
            "local_api_fallback",
        )

    for model_name in CLINICAL_SUMMARY_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                ),
            )
            text = getattr(response, "text", None)
            if isinstance(text, str) and text.strip():
                return text.strip(), model_name
        except Exception:
            continue

    return (
        build_deterministic_clinical_note(
            age=age,
            sex_raw=sex_raw,
            loc_raw=loc_raw,
            predicted_class_code=predicted_class_code,
            confidence=confidence,
            malignant_mass=malignant_mass,
            triage_status=triage_status,
            triage_decision=triage_decision,
            lang=lang,
        ),
        "local_api_fallback",
    )


# Cache model loading to prevent reload overhead
@st.cache_resource
def load_assets():
    preprocessor = joblib.load("models/metadata_preprocessor.pkl")
    label_encoder = joblib.load("models/label_encoder.pkl")
    calib_data = joblib.load("models/calibration_temperature.pkl")
    if isinstance(calib_data, dict):
        if "temperature" in calib_data:
            T = float(calib_data["temperature"])
        elif "temp" in calib_data:
            T = float(calib_data["temp"])
        else:
            T = float(next(iter(calib_data.values())))
    else:
        T = float(calib_data)

    cat_encoder = preprocessor.named_transformers_["cat"]
    sex_categories = list(cat_encoder.categories_[0])
    loc_categories = list(cat_encoder.categories_[1])

    cnn_model = keras.models.load_model("models/best_cnn_model.keras")
    gap_layer = None
    for layer in cnn_model.layers:
        if (
            isinstance(
                layer,
                (keras.layers.GlobalAveragePooling2D, tf.keras.layers.GlobalAveragePooling2D),
            )
            or "GlobalAveragePooling2D" in layer.__class__.__name__
        ):
            gap_layer = layer
            break
    if gap_layer is None:
        for layer in cnn_model.layers:
            if "global_average_pooling" in layer.name.lower() or "gap" in layer.name.lower():
                gap_layer = layer
                break
    if gap_layer is None:
        raise ValueError("Could not resolve GlobalAveragePooling2D layer in best_cnn_model.keras!")

    feature_extractor = keras.Model(
        inputs=cnn_model.input,
        outputs=gap_layer.output,
    )

    fusion_model_path = "models/best_fusion_model.keras"
    if not os.path.exists(fusion_model_path):
        raise FileNotFoundError(
            f"Required model file '{fusion_model_path}' not found! "
            "Please ensure 'best_fusion_model.keras' is located in the 'models/' directory."
        )
    fusion_model = keras.models.load_model(fusion_model_path)
    original_final_layer = fusion_model.layers[-1]
    penultimate_output = fusion_model.layers[-2].output

    logits_layer = keras.layers.Dense(7, activation=None, name="logits_output_app")
    logits_tensor = logits_layer(penultimate_output)
    logits_model = keras.Model(inputs=fusion_model.input, outputs=logits_tensor)
    logits_layer.set_weights(original_final_layer.get_weights())

    dummy_input = np.random.rand(1, 1299)
    pred_orig = fusion_model(dummy_input, training=False).numpy()
    logits = logits_model(dummy_input, training=False).numpy()
    z = logits - logits.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    pred_reconstructed = exp_z / exp_z.sum(axis=1, keepdims=True)
    max_diff = float(np.abs(pred_orig - pred_reconstructed).max())
    sanity_passed = bool(max_diff < 1e-4)

    return (
        preprocessor,
        label_encoder,
        T,
        feature_extractor,
        fusion_model,
        logits_model,
        sanity_passed,
        max_diff,
        sex_categories,
        loc_categories,
    )


def run_multimodal_inference(
    image_bytes: bytes,
    age: int | float,
    sex_raw: str,
    loc_raw: str,
    preprocessor,
    label_encoder,
    T: float,
    feature_extractor,
    logits_model,
) -> dict:
    """Execute multimodal inference & asymmetric safety triage using canonical English keys."""
    img_tf = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    shape = tf.shape(img_tf)
    h, w = shape[0], shape[1]

    if h.numpy() != 450 or w.numpy() != 600:
        img_tf = tf.image.resize(img_tf, [450, 600])

    img_224 = tf.image.resize(img_tf, [224, 224])
    img_final = tf.cast(img_224, tf.float32)
    img_batch = tf.expand_dims(img_final, axis=0)

    image_features = feature_extractor(img_batch, training=False).numpy()

    meta_data = pd.DataFrame(
        [
            {
                "age": float(age),
                "sex": sex_raw,
                "localization": loc_raw,
            }
        ]
    )
    meta_features = preprocessor.transform(meta_data)
    meta_features = np.asarray(
        meta_features.todense() if hasattr(meta_features, "todense") else meta_features
    )

    fused_vector = np.concatenate([image_features, meta_features], axis=1)

    raw_logits = logits_model(fused_vector, training=False).numpy()
    calibrated_logits = raw_logits / T

    z = calibrated_logits - calibrated_logits.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    calibrated_probs = (exp_z / exp_z.sum(axis=1, keepdims=True))[0]

    predicted_class_idx = int(calibrated_probs.argmax())
    predicted_class_code = str(label_encoder.classes_[predicted_class_idx])
    confidence = float(calibrated_probs[predicted_class_idx])

    malignant_idxs = [list(label_encoder.classes_).index(c) for c in MALIGNANT_CLASSES]
    malignant_mass = float(sum(calibrated_probs[i] for i in malignant_idxs))

    if malignant_mass >= MALIGNANT_MASS_THRESHOLD:
        triage_key = "red"
        triage_status = "red"
    elif confidence >= BENIGN_CONFIDENCE_THRESHOLD:
        triage_key = "green"
        triage_status = "green"
    else:
        triage_key = "orange"
        triage_status = "orange"

    return {
        "calibrated_probs": calibrated_probs,
        "predicted_class_idx": predicted_class_idx,
        "predicted_class_code": predicted_class_code,
        "confidence": confidence,
        "malignant_mass": malignant_mass,
        "triage_key": triage_key,
        "triage_status": triage_status,
        "meta_features": meta_features,
    }


def main():
    current_lang = st.session_state.get("lang", "en")
    if current_lang not in SUPPORTED_LANGUAGES:
        current_lang = "en"

    # App title and page configuration (must be first Streamlit call)
    st.set_page_config(
        page_title=t("page_title", current_lang),
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Sidebar Language Switcher (preserves all widget states across EN/FR toggles)
    lang = st.sidebar.radio(
        t("language_label", current_lang),
        options=list(SUPPORTED_LANGUAGES),
        format_func=lambda code: LANGUAGE_LABELS[code],
        horizontal=True,
        key="lang",
    )

    with st.spinner(t("spinner_init_models", lang)):
        (
            preprocessor,
            label_encoder,
            T,
            feature_extractor,
            fusion_model,
            logits_model,
            sanity_passed,
            sanity_max_diff,
            sex_categories,
            loc_categories,
        ) = load_assets()

    # Initialize language-independent canonical widget state defaults
    if "patient_age" not in st.session_state:
        st.session_state["patient_age"] = 50
    if "patient_sex" not in st.session_state or st.session_state["patient_sex"] not in sex_categories:
        st.session_state["patient_sex"] = sex_categories[0]
    if "patient_loc" not in st.session_state or st.session_state["patient_loc"] not in loc_categories:
        st.session_state["patient_loc"] = loc_categories[0]

    def _on_demo_toggle():
        if st.session_state.get("load_demo_checkbox", False):
            st.session_state["patient_age"] = 35
            st.session_state["patient_sex"] = (
                "female" if "female" in sex_categories else sex_categories[0]
            )
            st.session_state["patient_loc"] = (
                "trunk" if "trunk" in loc_categories else loc_categories[0]
            )
        else:
            st.session_state["patient_age"] = 50
            st.session_state["patient_sex"] = sex_categories[0]
            st.session_state["patient_loc"] = loc_categories[0]

    # Sidebar - Patient Demographics & Image Input
    st.sidebar.markdown("---")
    st.sidebar.header(t("sidebar_header", lang))
    st.sidebar.markdown("---")
    st.sidebar.subheader(t("sidebar_benchmark_header", lang))
    load_demo = st.sidebar.checkbox(
        t("sidebar_load_demo_label", lang),
        key="load_demo_checkbox",
        on_change=_on_demo_toggle,
    )

    uploaded_file = st.sidebar.file_uploader(
        t("sidebar_upload_label", lang),
        type=["jpg", "jpeg", "png"],
        key="uploaded_lesion_file",
    )
    age = st.sidebar.slider(
        t("sidebar_age_label", lang),
        min_value=0,
        max_value=100,
        step=1,
        key="patient_age",
    )

    # Canonical English keys remain the underlying option values; format_func handles display only
    selected_sex_raw = st.sidebar.selectbox(
        t("sidebar_sex_label", lang),
        options=sex_categories,
        format_func=lambda key: get_sex_label(key, lang),
        key="patient_sex",
    )

    selected_loc_raw = st.sidebar.selectbox(
        t("sidebar_loc_label", lang),
        options=loc_categories,
        format_func=lambda key: get_localization_label(key, lang),
        key="patient_loc",
    )

    st.sidebar.markdown("---")
    sidebar_gemini_api_key = st.sidebar.text_input(
        t("sidebar_gemini_key_label", lang),
        value="",
        type="password",
        key="gemini_api_key_input",
    )
    gemini_api_key = resolve_gemini_api_key(sidebar_gemini_api_key)

    st.sidebar.markdown("---")
    st.sidebar.subheader(t("sidebar_about_header", lang))
    st.sidebar.markdown(t("sidebar_about_body", lang, temp=T))

    st.sidebar.markdown("---")
    st.sidebar.caption(t("sidebar_disclaimer", lang))

    # Main Title & Navigation Tabs
    st.title(t("main_title", lang))
    st.markdown(t("main_subtitle", lang))

    tab1, tab2, tab3 = st.tabs(
        [
            t("tab_diagnostic", lang),
            t("tab_library", lang),
            t("tab_diagnostics", lang),
        ]
    )

    malignant_threshold_pct = f"{MALIGNANT_MASS_THRESHOLD * 100:.1f}"
    confidence_threshold_pct = f"{BENIGN_CONFIDENCE_THRESHOLD * 100:.1f}"

    # ==========================================================================
    # TAB 1: DIAGNOSTIC STUDIO
    # ==========================================================================
    with tab1:
        col1, col2 = st.columns([1, 1.2])

        image_to_process = None
        image_bytes = None
        demo_missing = False
        demo_path = os.path.join("test_images", "ISIC_0024700.jpg")

        if uploaded_file is not None:
            image_to_process = Image.open(uploaded_file)
            image_bytes = uploaded_file.getvalue()
        elif load_demo:
            if os.path.exists(demo_path):
                image_to_process = Image.open(demo_path)
                with open(demo_path, "rb") as f:
                    image_bytes = f.read()
            else:
                demo_missing = True

        if image_to_process is not None and image_bytes is not None:
            with col1:
                st.subheader(t("tab1_preview_header", lang))
                st.image(image_to_process, use_container_width=True)
                st.info(
                    t(
                        "tab1_metadata_summary",
                        lang,
                        age=age,
                        sex=get_sex_label(selected_sex_raw, lang),
                        site=get_localization_label(selected_loc_raw, lang),
                    )
                )

            with col2:
                st.subheader(t("tab1_analysis_header", lang))

                with st.spinner(t("spinner_inference", lang)):
                    result = run_multimodal_inference(
                        image_bytes=image_bytes,
                        age=age,
                        sex_raw=selected_sex_raw,
                        loc_raw=selected_loc_raw,
                        preprocessor=preprocessor,
                        label_encoder=label_encoder,
                        T=T,
                        feature_extractor=feature_extractor,
                        logits_model=logits_model,
                    )

                    calibrated_probs = result["calibrated_probs"]
                    predicted_class_code = result["predicted_class_code"]
                    confidence = result["confidence"]
                    malignant_mass = result["malignant_mass"]
                    triage_status = result["triage_status"]

                    if triage_status == "red":
                        triage_decision = t("triage_red_decision", lang)
                        triage_desc = t(
                            "triage_red_desc",
                            lang,
                            malignant_mass=malignant_mass,
                            malignant_threshold_pct=malignant_threshold_pct,
                        )
                    elif triage_status == "green":
                        triage_decision = t("triage_green_decision", lang)
                        triage_desc = t(
                            "triage_green_desc",
                            lang,
                            confidence=confidence,
                            malignant_mass=malignant_mass,
                        )
                    else:
                        triage_decision = t("triage_orange_decision", lang)
                        triage_desc = t(
                            "triage_orange_desc",
                            lang,
                            confidence=confidence,
                            confidence_threshold=BENIGN_CONFIDENCE_THRESHOLD,
                        )

                    triage_prefix = t("triage_decision_prefix", lang)
                    if triage_status == "red":
                        st.error(f"🔴 **{triage_prefix}: {triage_decision}**\n\n{triage_desc}")
                    elif triage_status == "orange":
                        st.warning(f"🟡 **{triage_prefix}: {triage_decision}**\n\n{triage_desc}")
                    else:
                        st.success(f"🟢 **{triage_prefix}: {triage_decision}**\n\n{triage_desc}")

                    st.markdown(
                        t(
                            "tab1_top_class",
                            lang,
                            code=predicted_class_code,
                            diagnosis=get_diagnosis_label(predicted_class_code, lang),
                        )
                    )
                    st.markdown(
                        t(
                            "tab1_confidence_metrics",
                            lang,
                            confidence=confidence,
                            malignant_mass=malignant_mass,
                        )
                    )

                    st.markdown("---")
                    st.markdown(t("tab1_prob_dist_header", lang))

                    prob_df = pd.DataFrame(
                        {
                            "Class": [
                                label_encoder.classes_[i] for i in range(len(calibrated_probs))
                            ],
                            "Diagnosis": [
                                get_diagnosis_label(label_encoder.classes_[i], lang)
                                for i in range(len(calibrated_probs))
                            ],
                            "Calibrated Probability": calibrated_probs,
                            "Tier": [
                                get_risk_badge(label_encoder.classes_[i], lang)
                                for i in range(len(calibrated_probs))
                            ],
                        }
                    ).sort_values(by="Calibrated Probability", ascending=False)

                    for _, row in prob_df.iterrows():
                        cls_code = row["Class"]
                        prob_val = row["Calibrated Probability"]
                        badge = get_risk_badge(cls_code, lang)

                        st.write(f"{badge} **{cls_code.upper()}** - {row['Diagnosis']}")
                        st.progress(float(prob_val), text=f"{prob_val:.2%}")

                    # ==========================================
                    # GEMMA 4 CLINICAL NOTE (google-genai SDK + LOCAL FALLBACK)
                    # ==========================================
                    st.markdown("---")
                    st.markdown(t("tab1_gemini_header", lang))

                    image_hash = hashlib.sha256(image_bytes).hexdigest()
                    note_cache = st.session_state.setdefault("clinical_notes_cache", {})
                    note_cache_key = (
                        image_hash,
                        int(age),
                        selected_sex_raw,
                        selected_loc_raw,
                        lang,
                    )

                    cached_entry = note_cache.get(note_cache_key)
                    should_regenerate = cached_entry is None or (
                        cached_entry[1] == "local_no_key" and bool(gemini_api_key)
                    )

                    if should_regenerate:
                        with st.spinner(t("tab1_gemini_spinner", lang)):
                            note_text, note_source = generate_clinical_note(
                                api_key=gemini_api_key,
                                age=age,
                                sex_raw=selected_sex_raw,
                                loc_raw=selected_loc_raw,
                                predicted_class_code=predicted_class_code,
                                confidence=confidence,
                                malignant_mass=malignant_mass,
                                triage_status=triage_status,
                                triage_decision=triage_decision,
                                lang=lang,
                            )
                        note_cache[note_cache_key] = (note_text, note_source)
                    else:
                        note_text, note_source = cached_entry

                    st.success(note_text)
                    if note_source in CLINICAL_SUMMARY_MODELS:
                        st.caption(t("clinical_note_caption_gemma", lang, model_name=note_source))
                    elif note_source == "local_no_key":
                        st.caption(t("clinical_note_caption_local_no_key", lang))
                    else:
                        st.caption(t("clinical_note_caption_local_fallback", lang))

        elif demo_missing:
            st.warning(t("tab1_demo_missing_warning", lang, demo_path=demo_path))
        else:
            st.info(t("tab1_no_image_info", lang))

    # ==========================================================================
    # TAB 2: SKIN LESION LIBRARY
    # ==========================================================================
    with tab2:
        st.subheader(t("tab2_header", lang))
        st.markdown(t("tab2_intro", lang))

        st.markdown(t("tab2_tier1_header", lang))
        st.markdown(
            t("tab2_tier1_desc", lang, malignant_threshold_pct=malignant_threshold_pct)
        )

        col_t1_a, col_t1_b, col_t1_c = st.columns(3)
        with col_t1_a:
            st.error(f"#### 🔴 MEL — {get_diagnosis_label('mel', lang)}")
            st.markdown(t("tab2_mel_subtitle", lang))
            st.caption(t("tab2_mel_desc", lang))
        with col_t1_b:
            st.error(f"#### 🔴 BCC — {get_diagnosis_label('bcc', lang)}")
            st.markdown(t("tab2_bcc_subtitle", lang))
            st.caption(t("tab2_bcc_desc", lang))
        with col_t1_c:
            st.error(f"#### 🔴 AKIEC — {get_diagnosis_label('akiec', lang)}")
            st.markdown(t("tab2_akiec_subtitle", lang))
            st.caption(t("tab2_akiec_desc", lang))

        st.markdown("---")

        st.markdown(t("tab2_tier2_header", lang))
        st.markdown(
            t("tab2_tier2_desc", lang, confidence_threshold_pct=confidence_threshold_pct)
        )

        st.markdown("---")

        st.markdown(t("tab2_tier3_header", lang))
        st.markdown(
            t(
                "tab2_tier3_desc",
                lang,
                confidence_threshold_pct=confidence_threshold_pct,
                malignant_threshold_pct=malignant_threshold_pct,
            )
        )

        col_t3_a, col_t3_b, col_t3_c, col_t3_d = st.columns(4)
        with col_t3_a:
            st.success(f"#### 🟢 NV — {get_diagnosis_label('nv', lang)}")
            st.markdown(t("tab2_nv_subtitle", lang))
            st.caption(t("tab2_nv_desc", lang))
        with col_t3_b:
            st.success(f"#### 🟢 BKL — {get_diagnosis_label('bkl', lang)}")
            st.markdown(t("tab2_bkl_subtitle", lang))
            st.caption(t("tab2_bkl_desc", lang))
        with col_t3_c:
            st.success(f"#### 🟢 VASC — {get_diagnosis_label('vasc', lang)}")
            st.markdown(t("tab2_vasc_subtitle", lang))
            st.caption(t("tab2_vasc_desc", lang))
        with col_t3_d:
            st.success(f"#### 🟢 DF — {get_diagnosis_label('df', lang)}")
            st.markdown(t("tab2_df_subtitle", lang))
            st.caption(t("tab2_df_desc", lang))

    # ==========================================================================
    # TAB 3: MODEL DIAGNOSTICS & CALIBRATION
    # ==========================================================================
    with tab3:
        st.subheader(t("tab3_header", lang))
        st.markdown(t("tab3_intro", lang))

        sanity_status_str = (
            t("sanity_passed", lang, max_diff=sanity_max_diff)
            if sanity_passed
            else t("sanity_failed", lang, max_diff=sanity_max_diff)
        )

        col_diag1, col_diag2 = st.columns(2)
        with col_diag1:
            st.info(t("tab3_calib_temp", lang, temp=T))
        with col_diag2:
            st.info(t("tab3_logit_check", lang, status=sanity_status_str))

        st.markdown("---")

        col_tab_a, col_tab_b = st.columns(2)

        with col_tab_a:
            st.markdown(t("tab3_val_metrics_header", lang))
            metrics_df = pd.DataFrame(
                {
                    t("tab3_col_metric", lang): [
                        t("metric_accuracy", lang),
                        t("metric_balanced_accuracy", lang),
                        t("metric_macro_recall", lang),
                        t("metric_macro_precision", lang),
                        t("metric_macro_f1", lang),
                    ],
                    t("tab3_col_fusion_model", lang): [
                        "72.59%",
                        "71.78%",
                        "71.78%",
                        "56.63%",
                        "62.04%",
                    ],
                }
            )
            st.table(metrics_df)

        with col_tab_b:
            st.markdown(t("tab3_tradeoff_header", lang))
            tradeoff_data = pd.DataFrame(
                {
                    t("tab3_col_threshold", lang): [0.0, 0.5, 0.6, 0.7, 0.8, 0.9],
                    t("tab3_col_coverage", lang): [
                        "100.0%",
                        "80.9%",
                        "68.0%",
                        "57.0%",
                        "45.6%",
                        "36.5%",
                    ],
                    t("tab3_col_retained_accuracy", lang): [
                        "72.59%",
                        "81.17%",
                        "86.59%",
                        "91.60%",
                        "95.04%",
                        "97.26%",
                    ],
                    t("tab3_col_retained_recall", lang): [
                        "71.78%",
                        "78.77%",
                        "82.20%",
                        "85.66%",
                        "85.04%",
                        "78.07%",
                    ],
                }
            )
            st.table(tradeoff_data)

        st.markdown("---")

        st.markdown(t("tab3_primary_gallery_header", lang))
        st.markdown(t("tab3_primary_gallery_desc", lang))

        plots_dir = os.path.join("artifacts", "plots")

        primary_plots = [
            ("final_comparison_overall.png", t("plot_primary_1", lang)),
            ("final_comparison_per_class_recall.png", t("plot_primary_2", lang)),
            ("reliability_diagram_calibrated.png", t("plot_primary_3", lang)),
            ("confidence_threshold_tradeoff.png", t("plot_primary_4", lang)),
            ("confusion_matrix_fusion.png", t("plot_primary_5", lang)),
            ("final_comparison_confusion_matrices.png", t("plot_primary_6", lang)),
        ]

        col_p1, col_p2 = st.columns(2)
        rendered_primary = 0

        for idx, (fname, title) in enumerate(primary_plots):
            fpath = os.path.join(plots_dir, fname)
            target_col = col_p1 if (idx % 2 == 0) else col_p2
            with target_col:
                if os.path.exists(fpath):
                    st.image(fpath, caption=title, use_container_width=True)
                    rendered_primary += 1
                else:
                    st.warning(t("tab3_chart_missing", lang, fname=fname, plots_dir=plots_dir))

        st.markdown("---")

        with st.expander(t("tab3_secondary_expander", lang)):
            st.markdown(t("tab3_secondary_desc", lang))

            secondary_plots = [
                ("class_distribution.png", t("plot_secondary_1", lang)),
                ("sample_images_per_class.png", t("plot_secondary_2", lang)),
                ("cnn_training_curves.png", t("plot_secondary_3", lang)),
                ("fusion_training_curves.png", t("plot_secondary_4", lang)),
                ("confusion_matrix_cnn.png", t("plot_secondary_5", lang)),
                ("confusion_matrix_random_forest_(metadata_only).png", t("plot_secondary_6", lang)),
                ("confusion_matrix_xgboost_(metadata_only).png", t("plot_secondary_7", lang)),
            ]

            col_s1, col_s2 = st.columns(2)
            for idx, (fname, title) in enumerate(secondary_plots):
                fpath = os.path.join(plots_dir, fname)
                target_col = col_s1 if (idx % 2 == 0) else col_s2
                with target_col:
                    if os.path.exists(fpath):
                        st.image(fpath, caption=title, use_container_width=True)


if __name__ == "__main__":
    main()
