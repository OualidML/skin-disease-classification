import hashlib
import hmac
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
from ui_theme import (
    inject_clinical_theme,
    render_admin_diagnostics_kpis,
    render_brand_header,
    render_clinical_note_card,
    render_empty_studio_card,
    render_kpi_strip,
    render_lesion_viewport,
    render_probability_bars,
    render_skin_lesion_library,
    render_triage_banner,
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

_HEX_CHARS = frozenset("0123456789abcdef")


def resolve_admin_password_hash() -> str:
    """Resolve the SHA-256 hex digest for the hidden admin gate (fails closed):
    1. st.secrets.get("ADMIN_PASSWORD_HASH") (guarded if secrets.toml is absent)
    2. os.getenv("ADMIN_PASSWORD_HASH")
    3. Empty string "" (fail closed — no hardcoded fallback)
    """
    try:
        secret_hash = st.secrets.get("ADMIN_PASSWORD_HASH")
        if isinstance(secret_hash, str) and secret_hash.strip():
            return secret_hash.strip().lower()
    except Exception:
        pass

    env_hash = os.getenv("ADMIN_PASSWORD_HASH")
    if isinstance(env_hash, str) and env_hash.strip():
        return env_hash.strip().lower()

    return ""


def verify_admin_password(entered_password: str, expected_hash: str) -> bool:
    """Verify entered credentials against a 64-char SHA-256 hex digest in constant time.

    Fails closed when expected_hash is unset/malformed or entered_password is empty.
    """
    if not isinstance(expected_hash, str):
        return False
    normalized_hash = expected_hash.strip().lower()
    if len(normalized_hash) != 64 or any(ch not in _HEX_CHARS for ch in normalized_hash):
        return False
    if not isinstance(entered_password, str) or not entered_password:
        return False
    entered_digest = hashlib.sha256(entered_password.encode("utf-8")).hexdigest()
    return hmac.compare_digest(entered_digest, normalized_hash)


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

    # Initialize language-independent UI theme mode (defaults to Light Mode)
    if "ui_theme_mode" not in st.session_state or st.session_state["ui_theme_mode"] not in (
        "light",
        "dark",
    ):
        st.session_state["ui_theme_mode"] = "light"
    theme_mode = st.session_state["ui_theme_mode"]

    # App title and page configuration (must be first Streamlit call)
    st.set_page_config(
        page_title=t("page_title", current_lang),
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_clinical_theme(theme=theme_mode)

    # Sidebar Language Switcher (preserves all widget states across EN/FR toggles)
    lang = st.sidebar.radio(
        t("language_label", current_lang),
        options=list(SUPPORTED_LANGUAGES),
        format_func=lambda code: LANGUAGE_LABELS[code],
        horizontal=True,
        key="lang",
    )

    # Sidebar Light / Dark Clinical Theme Switcher (fixed internal keys, persists across EN/FR)
    theme_mode = st.sidebar.radio(
        t("theme_mode_label", lang),
        options=["light", "dark"],
        format_func=lambda m: t(f"theme_{m}", lang),
        horizontal=True,
        key="ui_theme_mode",
    )

    # Invisible ?admin=true gate state (persists across EN <-> FR language toggles)
    st.session_state.setdefault("admin_authenticated", False)
    is_admin_url = str(st.query_params.get("admin", "false")).strip().lower() == "true"
    is_admin_authenticated = bool(st.session_state["admin_authenticated"])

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

    # Sidebar - Patient Demographics & Image Input (Always visible to Doctors)
    st.sidebar.markdown("---")
    st.sidebar.header(t("sidebar_header", lang))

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

    # Admin-only sidebar controls (strictly hidden unless admin_authenticated is True)
    if is_admin_authenticated:
        st.sidebar.markdown("---")
        st.sidebar.subheader(t("sidebar_benchmark_header", lang))
        load_demo = st.sidebar.checkbox(
            t("sidebar_load_demo_label", lang),
            key="load_demo_checkbox",
            on_change=_on_demo_toggle,
        )

        st.sidebar.markdown("---")
        sidebar_gemini_api_key = st.sidebar.text_input(
            t("sidebar_gemini_key_label", lang),
            value="",
            type="password",
            key="gemini_api_key_input",
        )

        st.sidebar.markdown("---")
        st.sidebar.subheader(t("sidebar_about_header", lang))
        st.sidebar.markdown(t("sidebar_about_body", lang, temp=T))
    else:
        load_demo = False
        sidebar_gemini_api_key = ""

    # Always resolve API key (keeps st.secrets / GEMINI_API_KEY env working in Doctor View)
    gemini_api_key = resolve_gemini_api_key(sidebar_gemini_api_key)

    st.sidebar.markdown("---")
    st.sidebar.caption(t("sidebar_disclaimer", lang))

    # Discreet Admin Gate Card (ZERO elements rendered unless ?admin=true or authenticated)
    if is_admin_url or is_admin_authenticated:
        st.sidebar.markdown("---")
        if not is_admin_authenticated:
            with st.sidebar.form("admin_gate_form", clear_on_submit=True):
                st.caption(t("admin_gate_title", lang))
                entered_pw = st.text_input(
                    t("admin_password_label", lang),
                    type="password",
                    placeholder=t("admin_password_placeholder", lang),
                    key="admin_password_input",
                )
                submitted = st.form_submit_button(
                    t("admin_unlock_button", lang),
                    width="stretch",
                )
                if submitted:
                    expected_hash = resolve_admin_password_hash()
                    if verify_admin_password(entered_pw, expected_hash):
                        st.session_state["admin_authenticated"] = True
                        st.session_state.pop("admin_auth_error", None)
                        st.rerun()
                    else:
                        st.session_state["admin_auth_error"] = True
                        st.warning(t("admin_invalid_password", lang))
        else:
            st.sidebar.caption(t("admin_active_badge", lang))
            if st.sidebar.button(
                t("admin_lock_button", lang),
                key="admin_lock_btn",
                width="stretch",
            ):
                st.session_state["admin_authenticated"] = False
                st.session_state.pop("gemini_api_key_input", None)
                st.session_state.pop("load_demo_checkbox", None)
                st.session_state.pop("clinical_notes_cache", None)
                st.session_state.pop("admin_auth_error", None)
                st.query_params.pop("admin", None)
                st.rerun()

    # Main Brand Header & Navigation Tabs (2 tabs for Doctors, 3 tabs for Admin)
    render_brand_header(lang, theme=theme_mode)

    tab_labels = [
        t("tab_diagnostic", lang),
        t("tab_library", lang),
    ]
    if is_admin_authenticated:
        tab_labels.append(t("tab_diagnostics", lang))

    tabs = st.tabs(tab_labels)
    tab1, tab2 = tabs[0], tabs[1]
    tab3 = tabs[2] if is_admin_authenticated else None

    malignant_threshold_pct = f"{MALIGNANT_MASS_THRESHOLD * 100:.1f}"
    confidence_threshold_pct = f"{BENIGN_CONFIDENCE_THRESHOLD * 100:.1f}"

    # ==========================================================================
    # TAB 1: DIAGNOSTIC STUDIO
    # ==========================================================================
    with tab1:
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
            col1, col2 = st.columns([1, 1.25], gap="large")

            with col1:
                render_lesion_viewport(
                    image_to_process=image_to_process,
                    age=age,
                    sex_label=get_sex_label(selected_sex_raw, lang),
                    site_label=get_localization_label(selected_loc_raw, lang),
                    lang=lang,
                )

            with col2:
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
                        metric_pill = t(
                            "triage_metric_malignant_mass",
                            lang,
                            malignant_mass=malignant_mass,
                        )
                    elif triage_status == "green":
                        triage_decision = t("triage_green_decision", lang)
                        triage_desc = t(
                            "triage_green_desc",
                            lang,
                            confidence=confidence,
                            malignant_mass=malignant_mass,
                        )
                        metric_pill = t(
                            "triage_metric_confidence",
                            lang,
                            confidence=confidence,
                        )
                    else:
                        triage_decision = t("triage_orange_decision", lang)
                        triage_desc = t(
                            "triage_orange_desc",
                            lang,
                            confidence=confidence,
                            confidence_threshold=BENIGN_CONFIDENCE_THRESHOLD,
                        )
                        metric_pill = t(
                            "triage_metric_confidence",
                            lang,
                            confidence=confidence,
                        )

                    render_triage_banner(
                        triage_status=triage_status,
                        triage_prefix=t("triage_decision_prefix", lang),
                        triage_decision=triage_decision,
                        triage_desc=triage_desc,
                        metric_pill=metric_pill,
                    )

                    render_kpi_strip(
                        predicted_class_code=predicted_class_code,
                        diagnosis_label=get_diagnosis_label(predicted_class_code, lang),
                        confidence=confidence,
                        malignant_mass=malignant_mass,
                        malignant_threshold=MALIGNANT_MASS_THRESHOLD,
                        lang=lang,
                    )

                    prob_rows = sorted(
                        [
                            {
                                "code": str(label_encoder.classes_[i]),
                                "diagnosis": get_diagnosis_label(str(label_encoder.classes_[i]), lang),
                                "prob": float(calibrated_probs[i]),
                            }
                            for i in range(len(calibrated_probs))
                        ],
                        key=lambda item: item["prob"],
                        reverse=True,
                    )
                    render_probability_bars(prob_rows, lang=lang)

                    # ==========================================
                    # GEMMA 4 CLINICAL NOTE (google-genai SDK + LOCAL FALLBACK)
                    # ==========================================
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
                        spinner_key = (
                            "tab1_gemini_spinner"
                            if is_admin_authenticated
                            else "tab1_note_spinner_doctor"
                        )
                        with st.spinner(t(spinner_key, lang)):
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

                    is_gemma_source = note_source in CLINICAL_SUMMARY_MODELS or str(
                        note_source
                    ).startswith("gemma-")
                    if is_admin_authenticated:
                        if is_gemma_source:
                            note_caption = t(
                                "clinical_note_caption_gemma",
                                lang,
                                model_name=note_source,
                            )
                        elif note_source == "local_no_key":
                            note_caption = t("clinical_note_caption_local_no_key", lang)
                        else:
                            note_caption = t("clinical_note_caption_local_fallback", lang)
                    else:
                        if is_gemma_source:
                            note_caption = t("clinical_note_caption_ai_doctor", lang)
                        else:
                            note_caption = t("clinical_note_caption_local_doctor", lang)

                    render_clinical_note_card(
                        note_text=note_text,
                        caption_text=note_caption,
                        lang=lang,
                    )

        elif demo_missing:
            st.warning(t("tab1_demo_missing_warning", lang, demo_path=demo_path))
        else:
            no_image_key = (
                "tab1_no_image_info" if is_admin_authenticated else "tab1_no_image_info_doctor"
            )
            render_empty_studio_card(t(no_image_key, lang), lang=lang)

    # ==========================================================================
    # TAB 2: SKIN LESION LIBRARY
    # ==========================================================================
    with tab2:
        render_skin_lesion_library(
            lang=lang,
            malignant_threshold_pct=malignant_threshold_pct,
            confidence_threshold_pct=confidence_threshold_pct,
        )

    # ==========================================================================
    # TAB 3: MODEL DIAGNOSTICS & CALIBRATION (ADMIN ONLY)
    # ==========================================================================
    if is_admin_authenticated and tab3 is not None:
        with tab3:
            st.subheader(t("tab3_header", lang))
            st.markdown(t("tab3_intro", lang))

            sanity_status_str = (
                t("sanity_passed", lang, max_diff=sanity_max_diff)
                if sanity_passed
                else t("sanity_failed", lang, max_diff=sanity_max_diff)
            )

            render_admin_diagnostics_kpis(
                temp=T,
                sanity_passed=sanity_passed,
                sanity_status_str=sanity_status_str,
                lang=lang,
            )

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
                        st.image(fpath, caption=title, width="stretch")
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
                            st.image(fpath, caption=title, width="stretch")


if __name__ == "__main__":
    main()
