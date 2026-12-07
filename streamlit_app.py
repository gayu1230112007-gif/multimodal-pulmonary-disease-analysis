
import sys
import tempfile
import contextlib
import io
from pathlib import Path

import streamlit as st

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="PulmoVision AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. SESSION STATE
# ==================================================

if "upload_version" not in st.session_state:
    st.session_state.upload_version = 0

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None


# ==================================================
# 3. LOAD TRAINED MODELS
# ==================================================

@st.cache_resource
def load_prediction_module():

    # Suppress command-line output during import
    with contextlib.redirect_stdout(io.StringIO()):
        from src import predict

    return predict


# ==================================================
# 4. PROFESSIONAL DASHBOARD DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #14283D, #245B78);
    padding: 32px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
}

.hero p {
    color: #D9E8F2;
    font-size: 16px;
}

.section-title {
    color: #17324D;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
}

.workflow-card {
    background: white;
    border: 1px solid #DCE5EE;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    min-height: 125px;
}

.result-card {
    background: white;
    border: 1px solid #DCE5EE;
    border-radius: 15px;
    padding: 25px;
}

.small-note {
    color: #65758B;
    font-size: 13px;
}

div.stButton > button {
    width: 100%;
    min-height: 45px;
    border-radius: 9px;
    font-weight: 600;
}

[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border: 1px solid #DCE5EE;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 5. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
    "<h1>🫁 Intelligent Pulmonary Analysis</h1>"
    "<p>Multimodal Artificial Intelligence combining "
    "Chest X-ray images and Clinical Text.</p>",
    unsafe_allow_html=True
)

    st.divider()

    st.subheader("AI Components")

    st.write("• CNN image feature extraction")
    st.write("• TF-IDF text feature extraction")
    st.write("• Multimodal feature fusion")
    st.write("• Random Forest classification")

    st.divider()

    st.subheader("Feature Information")

    st.metric("Image Features", "64")
    st.metric("Text Features", "3,000")
    st.metric("Combined Features", "3,064")

    st.divider()

    st.subheader("Model Evaluation")

    st.write("Accuracy: 61.52%")
    st.write("Precision: 59.17%")
    st.write("Recall: 56.83%")
    st.write("F1-score: 57.98%")

    st.caption("Previously measured test-set results.")


# ==================================================
# 6. MAIN HEADER
# ==================================================

st.markdown("""
<div class="hero">

    <h1>🫁 Intelligent Pulmonary Analysis</h1>

    <p>
    Multimodal Artificial Intelligence combining
    Chest X-ray images and Clinical Text.
    </p>

</div>
""", unsafe_allow_html=True)

st.info(
    "Experimental research prototype. "
    "The system provides Normal / Abnormal classification "
    "and is not a medical diagnosis."
)


# ==================================================
# 7. AI WORKFLOW VISUALIZATION
# ==================================================

st.markdown(
    '<div class="section-title">AI Processing Workflow</div>',
    unsafe_allow_html=True
)

workflow = st.columns(5)

workflow_steps = [
    ("🩻", "Chest X-ray", "Image Input"),
    ("🧠", "CNN", "64 Features"),
    ("📝", "Clinical Text", "TF-IDF"),
    ("🔗", "Feature Fusion", "3,064 Features"),
    ("📊", "Classifier", "Final Prediction")
]

for column, step in zip(workflow, workflow_steps):

    icon, title, description = step

    with column:

        st.markdown(
            f"""
            <div class="workflow-card">
                <div style="font-size:28px">{icon}</div>
                <b>{title}</b>
                <p class="small-note">{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

st.caption(
    "Image and clinical text features are extracted separately, "
    "combined, and passed to the trained classifier."
)


# ==================================================
# 8. RESET / NEW ANALYSIS
# ==================================================

st.markdown(
    '<div class="section-title">Patient Input</div>',
    unsafe_allow_html=True
)

if st.button("🔄 Reset / New Analysis"):

    st.session_state.upload_version += 1
    st.session_state.analysis_result = None

    st.rerun()


# ==================================================
# 9. INPUT SECTION
# ==================================================

left, right = st.columns(2, gap="large")

with left:

    st.subheader("1. Chest X-ray Upload")

    uploaded_image = st.file_uploader(
        "Choose a chest X-ray image",
        type=["png", "jpg", "jpeg"],
        key=f"image_{st.session_state.upload_version}"
    )

    if uploaded_image is not None:

        st.image(
            uploaded_image,
            caption="Uploaded Chest X-ray",
            use_container_width=True
        )


with right:

    st.subheader("2. Clinical Information")

    clinical_text = st.text_area(
        "Clinical indication / patient history",
        placeholder=(
            "Enter clinical indication or relevant "
            "patient history..."
        ),
        height=180,
        key=f"text_{st.session_state.upload_version}"
    )

    st.caption(
        "Use clinical indication text consistent "
        "with the model's training data."
    )


# ==================================================
# 10. PREDICTION BUTTON
# ==================================================

st.divider()

predict_button = st.button(
    "🔍 ANALYZE PULMONARY CONDITION",
    type="primary"
)


if predict_button:

    if uploaded_image is None:

        st.error("Please upload a chest X-ray image.")

    elif not clinical_text.strip():

        st.error("Please enter clinical information.")

    else:

        temp_path = None

        try:

            with st.spinner(
                "Analyzing chest X-ray and clinical information..."
            ):

                predict = load_prediction_module()

                suffix = (
                    Path(uploaded_image.name).suffix.lower()
                    or ".png"
                )

                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    delete=False
                ) as temp_file:

                    temp_file.write(
                        uploaded_image.getvalue()
                    )

                    temp_path = Path(temp_file.name)

                try:

                    # IMAGE FEATURE EXTRACTION
                    image_features = (
                        predict.extract_image_features(
                            str(temp_path)
                        )
                    )

                    # TEXT FEATURE EXTRACTION
                    text_features = (
                        predict.extract_text_features(
                            clinical_text
                        )
                    )

                    # MULTIMODAL FEATURE FUSION
                    fused_features = (
                        predict.combine_features(
                            image_features,
                            text_features
                        )
                    )

                    # FINAL CLASSIFICATION
                    classifier = predict.classifier

                    prediction = classifier.predict(
                        fused_features
                    )[0]

                    probabilities = (
                        classifier.predict_proba(
                            fused_features
                        )[0]
                    )

                    classes = list(classifier.classes_)

                    normal_probability = (
                        probabilities[classes.index(0)] * 100
                    )

                    abnormal_probability = (
                        probabilities[classes.index(1)] * 100
                    )

                    result = (
                        "Normal" if prediction == 0
                        else "Abnormal"
                    )

                    confidence = (
                        probabilities[
                            classes.index(prediction)
                        ] * 100
                    )

                    st.session_state.analysis_result = {
                        "result": result,
                        "confidence": confidence,
                        "normal": normal_probability,
                        "abnormal": abnormal_probability
                    }

                finally:

                    if temp_path and temp_path.exists():
                        temp_path.unlink()

        except Exception as error:

            st.session_state.analysis_result = None

            st.error(f"Prediction failed: {error}")


# ==================================================
# 11. DISPLAY PREDICTION RESULTS
# ==================================================

if st.session_state.analysis_result is not None:

    result_data = st.session_state.analysis_result

    result = result_data["result"]
    confidence = result_data["confidence"]
    normal_probability = result_data["normal"]
    abnormal_probability = result_data["abnormal"]

    st.divider()

    st.markdown(
        '<div class="section-title">Pulmonary Analysis Results</div>',
        unsafe_allow_html=True
    )

    if result == "Normal":

        st.success("Predicted Class: NORMAL")

    else:

        st.warning("Predicted Class: ABNORMAL")
        # ----------------------------------------------
# DISEASE STAGE DISPLAY
# ----------------------------------------------

st.subheader("Disease Stage Analysis")

if result == "Normal":

    st.success("Disease Stage: Not Applicable")

else:

    st.warning("Disease Stage: Not Determined")

    st.info(
        "The current AI model predicts only Normal or "
        "Abnormal. It is not trained to identify the "
        "specific pulmonary disease or its stage."
    )

    # Correctly rendered result - no raw HTML displayed

    st.markdown(
        '<div class="result-card">',
        unsafe_allow_html=True
    )

    st.caption("MODEL PREDICTION")

    st.markdown(f"## {result}")

    st.metric(
        "Model Confidence",
        f"{confidence:.2f}%"
    )

    st.caption(
        "Model-estimated probability for the predicted class."
    )

    st.markdown("</div>", unsafe_allow_html=True)

    # ----------------------------------------------
    # CLASS PROBABILITIES
    # ----------------------------------------------

    st.subheader("Class Probabilities")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Normal",
            f"{normal_probability:.2f}%"
        )

        st.progress(
            int(round(normal_probability))
        )

    with col2:

        st.metric(
            "Abnormal",
            f"{abnormal_probability:.2f}%"
        )

        st.progress(
            int(round(abnormal_probability))
        )

    # ----------------------------------------------
    # PROBABILITY CHART
    # ----------------------------------------------

    st.subheader("Prediction Probability Chart")

    chart_data = {
        "Class": ["Normal", "Abnormal"],
        "Probability (%)": [
            normal_probability,
            abnormal_probability
        ]
    }

    st.bar_chart(
        chart_data,
        x="Class",
        y="Probability (%)",
        horizontal=True
    )

    st.caption(
        "Probabilities are model outputs, not clinical certainty."
    )


# ==================================================
# 12. MODEL INFORMATION
# ==================================================

st.divider()

st.subheader("Model Information")

with st.expander("View Model Architecture and Evaluation"):

    st.write("**Image branch:** CNN feature extraction")

    st.write("**Text branch:** TF-IDF feature extraction")

    st.write(
        "**Feature fusion:** 64 image + 3,000 text features"
    )

    st.write("**Classifier:** Random Forest")

    st.write("**Test accuracy:** 61.52%")

    st.write("**Test precision:** 59.17%")

    st.write("**Test recall:** 56.83%")

    st.write("**Test F1-score:** 57.98%")


with st.expander("View Project Limitations"):

    st.write(
        "1. The model predicts only Normal or Abnormal."
    )

    st.write(
        "2. It does not identify specific pulmonary diseases."
    )

    st.write(
        "3. It does not predict disease stages."
    )

    st.write(
        "4. The text branch uses clinical indication text."
    )

    st.write(
        "5. Labels are report-derived proxy labels."
    )

    st.write(
        "6. Independent clinical validation is required."
    )


# ==================================================
# 13. PROFESSIONAL FOOTER
# ==================================================

st.divider()

st.markdown(
    "<h3 style='text-align:center;'>PulmoVision AI</h3>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>"
    "Multimodal AI for Pulmonary Disease Analysis"
    "</p>",
    unsafe_allow_html=True
)

st.caption(
    "Academic Research Prototype | "
    "Not a medical diagnosis or a replacement "
    "for qualified healthcare professionals."
)
