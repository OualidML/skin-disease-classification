"""Automated verification suite for EN/FR internationalization & model invariance.

Verifies:
1. Key Parity & Placeholder Parity between EN and FR translations with zero empty strings.
2. Exact compliance with the Mandatory Clinical Glossary (7 classes, 3 risk tiers, 3 sexes, 15 sites).
3. Preprocessor Invariance: every EN and FR UI option maps back to canonical English keys
   producing bit-for-bit identical 19-D feature vectors (zero silent all-zero encodings).
4. Inference Invariance: running the multimodal pipeline under EN vs. FR mode on an audit
   case produces identical calibrated probabilities, malignant mass, and triage decision.
5. App Syntax, Import, and Language-Switch Rendering Check.
"""

from __future__ import annotations

import io
import os
import py_compile
import string
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import i18n  # noqa: E402


def _extract_placeholders(template: str) -> set[str]:
    formatter = string.Formatter()
    return {field_name for _, field_name, _, _ in formatter.parse(template) if field_name is not None}


def test_1_key_parity_and_glossary():
    print("\n[TEST 1] Key Parity, Non-Empty Strings, Placeholder Parity & Mandatory Glossary")
    en_keys = set(i18n.TRANSLATIONS["en"].keys())
    fr_keys = set(i18n.TRANSLATIONS["fr"].keys())

    assert en_keys == fr_keys, (
        f"Key mismatch! Only in EN: {en_keys - fr_keys}; Only in FR: {fr_keys - en_keys}"
    )
    assert len(en_keys) > 0, "TRANSLATIONS dictionary must not be empty."

    for lang in ("en", "fr"):
        for key, value in i18n.TRANSLATIONS[lang].items():
            assert isinstance(value, str), f"{lang}[{key}] is not a str"
            assert value.strip() != "", f"{lang}[{key}] is empty or whitespace-only"

    for key in sorted(en_keys):
        en_ph = _extract_placeholders(i18n.TRANSLATIONS["en"][key])
        fr_ph = _extract_placeholders(i18n.TRANSLATIONS["fr"][key])
        assert en_ph == fr_ph, f"Placeholder mismatch for '{key}': EN={en_ph} vs FR={fr_ph}"

    # Verify exact Mandatory Clinical Glossary mappings
    expected_dx = {
        "mel": ("Melanoma", "Mélanome"),
        "bcc": ("Basal Cell Carcinoma", "Carcinome basocellulaire"),
        "akiec": (
            "Actinic Keratosis / Bowen's Disease",
            "Kératose actinique / Maladie de Bowen",
        ),
        "nv": ("Melanocytic Nevus", "Nævus mélanocytaire"),
        "bkl": ("Benign Keratosis", "Kératose bénigne"),
        "vasc": ("Vascular Lesion", "Lésion vasculaire"),
        "df": ("Dermatofibroma", "Dermatofibrome"),
    }
    for code, (en_val, fr_val) in expected_dx.items():
        assert i18n.get_diagnosis_label(code, "en") == en_val
        assert i18n.get_diagnosis_label(code, "fr") == fr_val

    expected_risk = {
        "risk_malignant": ("Malignant", "Malin"),
        "risk_precancerous": ("Pre-cancerous / In-situ", "Précancéreux / In situ"),
        "risk_benign": ("Benign", "Bénin"),
    }
    for key, (en_val, fr_val) in expected_risk.items():
        assert i18n.t(key, "en") == en_val
        assert i18n.t(key, "fr") == fr_val

    expected_sex_fr = {"male": "Homme", "female": "Femme", "unknown": "Inconnu"}
    for canon, fr_val in expected_sex_fr.items():
        assert i18n.get_sex_label(canon, "fr") == fr_val

    expected_loc_fr = {
        "scalp": "Cuir chevelu",
        "ear": "Oreille",
        "face": "Visage",
        "back": "Dos",
        "trunk": "Tronc",
        "chest": "Thorax / Poitrine",
        "upper extremity": "Membre supérieur",
        "abdomen": "Abdomen",
        "lower extremity": "Membre inférieur",
        "genital": "Zone génitale",
        "neck": "Cou",
        "hand": "Main",
        "foot": "Pied",
        "acral": "Zone acrale (paumes / plantes)",
        "unknown": "Inconnue",
    }
    for canon, fr_val in expected_loc_fr.items():
        assert i18n.get_localization_label(canon, "fr") == fr_val

    print(f"  PASS: {len(en_keys)} EN/FR keys match 1:1, 0 empty strings, 100% glossary verified.")


def test_2_preprocessor_invariance():
    print("\n[TEST 2] Preprocessor Invariance (3 sex x 15 localization -> 19-D vectors)")
    preprocessor = joblib.load(PROJECT_ROOT / "models" / "metadata_preprocessor.pkl")
    cat_encoder = preprocessor.named_transformers_["cat"]
    sex_categories = list(cat_encoder.categories_[0])
    loc_categories = list(cat_encoder.categories_[1])

    assert len(sex_categories) == 3, f"Expected 3 sex categories, got {sex_categories}"
    assert len(loc_categories) == 15, f"Expected 15 loc categories, got {loc_categories}"

    en_sex_reverse = i18n.get_sex_label_to_canonical_map("en")
    fr_sex_reverse = i18n.get_sex_label_to_canonical_map("fr")
    en_loc_reverse = i18n.get_localization_label_to_canonical_map("en")
    fr_loc_reverse = i18n.get_localization_label_to_canonical_map("fr")

    assert len(en_sex_reverse) == 3 and len(fr_sex_reverse) == 3
    assert len(en_loc_reverse) == 15 and len(fr_loc_reverse) == 15

    # Verify every single (sex, localization) combination across EN and FR produces
    # bit-for-bit identical 19-D feature vectors and never silently encodes as all-zeros.
    combinations_tested = 0
    for canonical_sex in sex_categories:
        en_sex_ui = i18n.get_sex_label(canonical_sex, "en")
        fr_sex_ui = i18n.get_sex_label(canonical_sex, "fr")
        assert en_sex_reverse[en_sex_ui] == canonical_sex
        assert fr_sex_reverse[fr_sex_ui] == canonical_sex

        for canonical_loc in loc_categories:
            en_loc_ui = i18n.get_localization_label(canonical_loc, "en")
            fr_loc_ui = i18n.get_localization_label(canonical_loc, "fr")
            assert en_loc_reverse[en_loc_ui] == canonical_loc
            assert fr_loc_reverse[fr_loc_ui] == canonical_loc

            df_en = pd.DataFrame(
                [
                    {
                        "age": 45.0,
                        "sex": en_sex_reverse[en_sex_ui],
                        "localization": en_loc_reverse[en_loc_ui],
                    }
                ]
            )
            df_fr = pd.DataFrame(
                [
                    {
                        "age": 45.0,
                        "sex": fr_sex_reverse[fr_sex_ui],
                        "localization": fr_loc_reverse[fr_loc_ui],
                    }
                ]
            )

            vec_en = preprocessor.transform(df_en)
            vec_fr = preprocessor.transform(df_fr)
            vec_en = np.asarray(vec_en.todense() if hasattr(vec_en, "todense") else vec_en)
            vec_fr = np.asarray(vec_fr.todense() if hasattr(vec_fr, "todense") else vec_fr)

            assert vec_en.shape == (1, 19), f"Expected (1, 19), got {vec_en.shape}"
            assert vec_fr.shape == (1, 19), f"Expected (1, 19), got {vec_fr.shape}"
            assert np.array_equal(vec_en, vec_fr), (
                f"Feature mismatch for ({canonical_sex}, {canonical_loc})"
            )

            # One-hot slice (indices 1..18) must have exactly two 1s (1 for sex + 1 for loc)
            one_hot_sum = float(vec_fr[0, 1:].sum())
            assert one_hot_sum == 2.0, (
                f"Silent unknown encoding detected for ({canonical_sex}, {canonical_loc}): "
                f"one-hot sum = {one_hot_sum}"
            )
            combinations_tested += 1

    print(
        f"  PASS: All {combinations_tested} (3 sex x 15 localization) EN/FR pairs map to "
        "bit-for-bit identical 19-D vectors with exact 2 active one-hot indicators."
    )


def test_3_app_syntax_and_import():
    print("\n[TEST 3] App Syntax & Clean Import Check")
    py_compile.compile(str(PROJECT_ROOT / "i18n.py"), doraise=True)
    py_compile.compile(str(PROJECT_ROOT / "app.py"), doraise=True)

    import app  # noqa: E402

    assert callable(app.load_assets)
    assert callable(app.run_multimodal_inference)
    assert callable(app.main)
    assert app.MALIGNANT_MASS_THRESHOLD == 0.15
    assert app.BENIGN_CONFIDENCE_THRESHOLD == 0.80
    assert app.MALIGNANT_CLASSES == ["mel", "bcc", "akiec"]
    print("  PASS: i18n.py and app.py compile and import cleanly with zero errors.")
    return app


def test_4_inference_invariance(app_module):
    print("\n[TEST 4] End-to-End Multimodal Inference Invariance (EN vs. FR)")
    (
        preprocessor,
        label_encoder,
        T,
        feature_extractor,
        _fusion_model,
        logits_model,
        sanity_passed,
        sanity_max_diff,
        sex_categories,
        loc_categories,
    ) = app_module.load_assets()

    assert sanity_passed, f"Logit reconstitution sanity check failed: max_diff={sanity_max_diff}"
    assert set(sex_categories) == set(i18n.CANONICAL_SEX_KEYS)
    assert set(loc_categories) == set(i18n.CANONICAL_LOCALIZATION_KEYS)

    # Use audit Case 2 (ISIC_0024700) if available, otherwise deterministic synthetic RGB JPEG
    audit_path = PROJECT_ROOT / "test_images" / "ISIC_0024700.jpg"
    if audit_path.exists():
        image_bytes = audit_path.read_bytes()
        sample_source = str(audit_path.name)
    else:
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 255, size=(450, 600, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG")
        image_bytes = buf.getvalue()
        sample_source = "synthetic_450x600.jpg"

    # Simulate selecting Case 2 metadata (age=35, female, trunk) under EN UI vs. FR UI
    en_sex_label = i18n.get_sex_label("female", "en")
    fr_sex_label = i18n.get_sex_label("female", "fr")
    en_loc_label = i18n.get_localization_label("trunk", "en")
    fr_loc_label = i18n.get_localization_label("trunk", "fr")

    assert fr_sex_label == "Femme"
    assert fr_loc_label == "Tronc"

    canonical_sex_from_en = i18n.get_sex_label_to_canonical_map("en")[en_sex_label]
    canonical_sex_from_fr = i18n.get_sex_label_to_canonical_map("fr")[fr_sex_label]
    canonical_loc_from_en = i18n.get_localization_label_to_canonical_map("en")[en_loc_label]
    canonical_loc_from_fr = i18n.get_localization_label_to_canonical_map("fr")[fr_loc_label]

    res_en = app_module.run_multimodal_inference(
        image_bytes=image_bytes,
        age=35,
        sex_raw=canonical_sex_from_en,
        loc_raw=canonical_loc_from_en,
        preprocessor=preprocessor,
        label_encoder=label_encoder,
        T=T,
        feature_extractor=feature_extractor,
        logits_model=logits_model,
    )
    res_fr = app_module.run_multimodal_inference(
        image_bytes=image_bytes,
        age=35,
        sex_raw=canonical_sex_from_fr,
        loc_raw=canonical_loc_from_fr,
        preprocessor=preprocessor,
        label_encoder=label_encoder,
        T=T,
        feature_extractor=feature_extractor,
        logits_model=logits_model,
    )

    assert np.array_equal(res_en["meta_features"], res_fr["meta_features"])
    assert np.array_equal(res_en["calibrated_probs"], res_fr["calibrated_probs"])
    assert res_en["predicted_class_code"] == res_fr["predicted_class_code"]
    assert res_en["confidence"] == res_fr["confidence"]
    assert res_en["malignant_mass"] == res_fr["malignant_mass"]
    assert res_en["triage_status"] == res_fr["triage_status"]
    assert res_en["triage_key"] == res_fr["triage_key"]

    # Also prove that formatting dynamic UI strings in EN & FR succeeds with zero errors
    for lang in ("en", "fr"):
        _ = i18n.t("sidebar_about_body", lang, temp=T)
        _ = i18n.t("tab3_calib_temp", lang, temp=T)
        _ = i18n.t("sanity_passed", lang, max_diff=sanity_max_diff)
        _ = i18n.t(
            "tab1_metadata_summary",
            lang,
            age=35,
            sex=i18n.get_sex_label(canonical_sex_from_en, lang),
            site=i18n.get_localization_label(canonical_loc_from_en, lang),
        )
        _ = i18n.t(
            "tab1_top_class",
            lang,
            code=res_en["predicted_class_code"],
            diagnosis=i18n.get_diagnosis_label(res_en["predicted_class_code"], lang),
        )
        _ = i18n.t(
            "tab1_confidence_metrics",
            lang,
            confidence=res_en["confidence"],
            malignant_mass=res_en["malignant_mass"],
        )
        _ = i18n.t(
            "triage_red_desc",
            lang,
            malignant_mass=res_en["malignant_mass"],
            malignant_threshold_pct=f"{app_module.MALIGNANT_MASS_THRESHOLD * 100:.1f}",
        )
        _ = i18n.t(
            "triage_green_desc",
            lang,
            confidence=res_en["confidence"],
            malignant_mass=res_en["malignant_mass"],
        )
        _ = i18n.t(
            "triage_orange_desc",
            lang,
            confidence=res_en["confidence"],
            confidence_threshold=app_module.BENIGN_CONFIDENCE_THRESHOLD,
        )

    print(
        f"  PASS: Audit sample '{sample_source}' (age=35, female/Femme, trunk/Tronc) "
        f"produced bit-for-bit identical inference under EN & FR:"
    )
    print(f"        Temperature T         = {T:.6f}")
    print(f"        Predicted Class       = {res_en['predicted_class_code']}")
    print(f"        Confidence            = {res_en['confidence']:.6%}")
    print(f"        Malignant Risk Mass   = {res_en['malignant_mass']:.6%}")
    print(f"        Triage Status         = {res_en['triage_status'].upper()}")
    print(f"        Max Prob Diff (EN-FR) = {np.abs(res_en['calibrated_probs'] - res_fr['calibrated_probs']).max():.12f}")


def test_5_api_key_resolution_and_gitignore(app_module):
    print("\n[TEST 5] Opaque API Key Precedence & .gitignore Secrets Protection")
    from unittest.mock import patch

    gitignore_lines = [
        line.strip()
        for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    ]
    assert ".streamlit/secrets.toml" in gitignore_lines, (
        ".streamlit/secrets.toml must be listed in .gitignore!"
    )

    # Test strict precedence: sidebar -> st.secrets -> os.getenv -> ""
    # Using opaque placeholder strings (no prefix/regex assumptions, including AQ.-style tokens)
    fake_secrets = {"GEMINI_API_KEY": "AQ.secret-placeholder-token"}
    with patch.object(app_module.st, "secrets", fake_secrets):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AQ.env-placeholder-token"}, clear=False):
            # 1. Sidebar takes precedence over secrets and env
            assert (
                app_module.resolve_gemini_api_key("AQ.sidebar-placeholder-token")
                == "AQ.sidebar-placeholder-token"
            )
            # 2. Blank sidebar falls back to st.secrets
            assert app_module.resolve_gemini_api_key("   ") == "AQ.secret-placeholder-token"

    # 3. Missing secret falls back to os.getenv
    with patch.object(app_module.st, "secrets", {}):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "opaque-env-placeholder"}, clear=False):
            assert app_module.resolve_gemini_api_key("") == "opaque-env-placeholder"

    # 4. Missing all sources returns empty string cleanly without raising
    with patch.object(app_module.st, "secrets", {}):
        env_backup = os.environ.pop("GEMINI_API_KEY", None)
        try:
            assert app_module.resolve_gemini_api_key("") == ""
        finally:
            if env_backup is not None:
                os.environ["GEMINI_API_KEY"] = env_backup

    print(
        "  PASS: .streamlit/secrets.toml is gitignored and opaque API key resolution "
        "follows sidebar -> st.secrets -> os.getenv with zero prefix checks."
    )


def test_6_gemma4_fallback_chain_and_bilingual_note(app_module):
    print("\n[TEST 6] Gemma 4 SDK Fallback Chain (26b -> 31b -> Local EN/FR) & requirements.txt")
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    req_lines = [
        line.strip().lower()
        for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert "google-genai" in req_lines, "google-genai must be listed in requirements.txt"

    sample_kwargs = dict(
        age=35,
        sex_raw="female",
        loc_raw="trunk",
        predicted_class_code="nv",
        confidence=0.61397052,
        malignant_mass=0.38289869,
        triage_status="red",
        triage_decision=i18n.t("triage_red_decision", "en"),
        lang="en",
    )

    # (a) Primary model gemma-4-26b-a4b-it called first with v1beta & system_instruction
    called_models = []
    client_init_kwargs = {}

    def _mock_client_primary(**kwargs):
        client_init_kwargs.update(kwargs)
        mock_client = MagicMock()

        def _gen(model, contents, config):
            called_models.append((model, config.system_instruction))
            return SimpleNamespace(text="Primary Gemma 4 clinical note.")

        mock_client.models.generate_content.side_effect = _gen
        return mock_client

    with patch.object(app_module.genai, "Client", side_effect=_mock_client_primary):
        text, source = app_module.generate_clinical_note(
            api_key="AQ.opaque-test-placeholder", **sample_kwargs
        )
    assert source == "gemma-4-26b-a4b-it", f"Expected primary model, got {source}"
    assert text == "Primary Gemma 4 clinical note."
    assert [m for m, _ in called_models] == ["gemma-4-26b-a4b-it"]
    assert client_init_kwargs["api_key"] == "AQ.opaque-test-placeholder"
    assert client_init_kwargs["http_options"].api_version == "v1beta"
    assert "4 to 6 sentences" in called_models[0][1]

    # (b) Secondary fallback to gemma-4-31b-it on primary error (e.g. 429/500)
    called_models_fallback = []

    def _mock_client_secondary(**kwargs):
        mock_client = MagicMock()

        def _gen(model, contents, config):
            called_models_fallback.append(model)
            if model == "gemma-4-26b-a4b-it":
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return SimpleNamespace(text="Secondary Gemma 4 31B clinical note.")

        mock_client.models.generate_content.side_effect = _gen
        return mock_client

    with patch.object(app_module.genai, "Client", side_effect=_mock_client_secondary):
        text2, source2 = app_module.generate_clinical_note(
            api_key="AQ.opaque-test-placeholder", **sample_kwargs
        )
    assert source2 == "gemma-4-31b-it", f"Expected secondary model, got {source2}"
    assert text2 == "Secondary Gemma 4 31B clinical note."
    assert called_models_fallback == ["gemma-4-26b-a4b-it", "gemma-4-31b-it"]

    # (c1) Both API calls fail -> deterministic EN & FR clinical fallback (no crash)
    called_models_both_fail = []

    def _mock_client_all_fail(**kwargs):
        mock_client = MagicMock()

        def _gen(model, contents, config):
            called_models_both_fail.append(model)
            raise RuntimeError("500 INTERNAL")

        mock_client.models.generate_content.side_effect = _gen
        return mock_client

    with patch.object(app_module.genai, "Client", side_effect=_mock_client_all_fail):
        text_en, source_en = app_module.generate_clinical_note(
            api_key="AQ.opaque-test-placeholder", **sample_kwargs
        )
    assert called_models_both_fail == ["gemma-4-26b-a4b-it", "gemma-4-31b-it"]
    assert source_en == "local_api_fallback"
    assert "35-year-old" in text_en and "61.40%" in text_en and "38.29%" in text_en and "15.0%" in text_en

    # (c2) No API key set -> immediate deterministic FR clinical fallback (no API call)
    fr_kwargs = dict(
        sample_kwargs,
        lang="fr",
        triage_decision=i18n.t("triage_red_decision", "fr"),
    )
    with patch.object(app_module.genai, "Client") as mock_no_key_client:
        text_fr, source_fr = app_module.generate_clinical_note(api_key="", **fr_kwargs)
        mock_no_key_client.assert_not_called()
    assert source_fr == "local_no_key"
    assert "35 ans" in text_fr and "Femme" in text_fr and "Tronc" in text_fr
    assert "Nævus mélanocytaire" in text_fr and "61.40%" in text_fr and "38.29%" in text_fr

    print(
        "  PASS: Gemma 4 fallback chain verified (gemma-4-26b-a4b-it -> gemma-4-31b-it -> "
        "deterministic local EN/FR clinical note) with v1beta HttpOptions."
    )


def main():
    print("=" * 72)
    print("RUNNING BILINGUAL (EN/FR) I18N & MODEL INVARIANCE VERIFICATION SUITE")
    print("=" * 72)
    test_1_key_parity_and_glossary()
    test_2_preprocessor_invariance()
    app_module = test_3_app_syntax_and_import()
    test_4_inference_invariance(app_module)
    test_5_api_key_resolution_and_gitignore(app_module)
    test_6_gemma4_fallback_chain_and_bilingual_note(app_module)
    print("\n" + "=" * 72)
    print("ALL 6 VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 72)


if __name__ == "__main__":
    main()
