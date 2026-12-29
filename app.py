
import re
import streamlit as st
from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import joblib

from RAG.shoresense_rag import (
    initialize_rag,
    ask_shoresense_final
)


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

NLP_DIR = BASE_DIR / "NLP" / "saved_models_retrained"

# Proposed application threshold, not a validated
# model-performance threshold.
YOLO_CONFIDENCE_THRESHOLD = 0.60


st.set_page_config(
    page_title="ShoreSense AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM STYLING
# =====================================================

st.markdown("""
<style>
    .main {
        background-color: #f4f8fb;
    }

    .main-title {
        font-size: 42px;
        font-weight: bold;
        color: #087e8b;
        text-align: center;
    }

    .sub-title {
        font-size: 18px;
        color: #526777;
        text-align: center;
    }

    .stButton button {
        background-color: #087e8b;
        color: white;
        border-radius: 8px;
        border: none;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD YOLO MODEL
# =====================================================

@st.cache_resource
def load_yolo_model():

    model_path = (
        BASE_DIR
        / "ComputerVision"
        / "YOLO_Results"
        / "ShoreSense_YOLOv8n"
        / "weights"
        / "best.pt"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"YOLO model not found: {model_path}"
        )

    return YOLO(str(model_path))


# =====================================================
# 4. LOAD NLP MODELS
# =====================================================

@st.cache_resource
def load_nlp_models():

    if not NLP_DIR.exists():

        raise FileNotFoundError(
            f"NLP model folder not found: {NLP_DIR}"
        )

    required_files = [
        "tfidf_vectorizer.pkl",
        "species_model.pkl",
        "condition_model.pkl",
        "gear_model.pkl",
        "urgency_model.pkl"
    ]

    for filename in required_files:

        file_path = NLP_DIR / filename

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required NLP model not found: {file_path}"
            )

    vectorizer = joblib.load(
        NLP_DIR / "tfidf_vectorizer.pkl"
    )

    species_model = joblib.load(
        NLP_DIR / "species_model.pkl"
    )

    condition_model = joblib.load(
        NLP_DIR / "condition_model.pkl"
    )

    gear_model = joblib.load(
        NLP_DIR / "gear_model.pkl"
    )

    urgency_model = joblib.load(
        NLP_DIR / "urgency_model.pkl"
    )

    return (
        vectorizer,
        species_model,
        condition_model,
        gear_model,
        urgency_model
    )


# =====================================================
# 5. MARINE INCIDENT RELEVANCE CHECK
# =====================================================

def is_marine_incident(report):

    text = report.lower()

    marine_keywords = [
        "dolphin",
        "turtle",
        "shark",
        "seal",
        "sea lion",
        "sea lions",
        "sea-lion",
        "sea-lions",
        "whale",
        "marine mammal",
        "marine animal",
        "marine wildlife",
        "sea animal",
        "sea turtle",
        "stranded animal",
        "entangled animal"
    ]

    negative_patterns = [
        r"\bno marine animal\b",
        r"\bno sea animal\b",
        r"\bno marine wildlife\b",
        r"\bno animal was seen\b",
        r"\bno animal was observed\b",
        r"\bno animal was found\b",
        r"\bno wildlife was seen\b",
        r"\bno wildlife was observed\b",
        r"\bwithout any marine animal\b",
        r"\bwithout a marine animal\b"
    ]

    for pattern in negative_patterns:

        if re.search(pattern, text):

            return False

    for keyword in marine_keywords:

        if keyword in text:

            return True

    return False


# =====================================================
# 6. NLP TEXT CLEANING
# =====================================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"http\S+|www\S+",
        "",
        text
    )

    text = re.sub(
        r"[^a-z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# =====================================================
# 7. FISHING GEAR CONTACT DETECTION
# =====================================================

def detect_attached_fishing_gear(report, ml_prediction):

    text = report.lower()

    gear_patterns = {
        "fishing_net": r"\b(?:fishing\s+)?nets?\b",
        "fishing_line": r"\b(?:fishing\s+)?lines?\b",
        "rope": r"\brope\b",
        "hook": r"\bhooks?\b",
        "plastic": r"\bplastic\b"
    }

    contact_pattern = (
        r"\b(?:"
        r"attached|"
        r"wrapped|"
        r"around|"
        r"embedded|"
        r"caught|"
        r"trapped|"
        r"entangled|"
        r"snared|"
        r"tangled|"
        r"stuck|"
        r"lodged|"
        r"piercing|"
        r"hooked|"
        r"cutting into|"
        r"tight around"
        r")\b"
    )

    negative_contact_pattern = (
        r"\b(?:"
        r"not\s+(?:attached|wrapped|caught|trapped|"
        r"entangled|tangled|embedded|hooked)|"
        r"never\s+(?:attached|wrapped|caught|trapped|"
        r"entangled|tangled)|"
        r"no\s+(?:(?:fishing\s+)?"
        r"(?:nets?|ropes?|hooks?|lines?|plastic|gear)"
        r"[\s,]*(?:(?:and|or)\s+)?){1,6}"
        r"(?:are\s+|is\s+)?"
        r"(?:attached|wrapped|caught|trapped|"
        r"entangled|tangled|embedded|hooked)|"
        r"without\s+(?:being\s+)?(?:attached|wrapped|"
        r"caught|trapped|entangled|tangled)"
        r")\b"
    )

    clauses = re.split(
        r"\b(?:but|however|although|whereas)\b|[.!?;]",
        text
    )

    detected_gear = []

    gear_was_mentioned = False

    for clause in clauses:

        clause = clause.strip()

        if not clause:
            continue

        for gear_name, gear_pattern in gear_patterns.items():

            matches = list(
                re.finditer(gear_pattern, clause)
            )

            if not matches:
                continue

            gear_was_mentioned = True

            for match in matches:

                start = max(0, match.start() - 65)

                end = min(
                    len(clause),
                    match.end() + 65
                )

                context = clause[start:end]

                negative_contact = bool(
                    re.search(
                        negative_contact_pattern,
                        context
                    )
                )

                if negative_contact:
                    continue

                positive_contact = bool(
                    re.search(
                        contact_pattern,
                        context
                    )
                )

                if positive_contact:

                    if gear_name not in detected_gear:

                        detected_gear.append(gear_name)

    if detected_gear:

        return detected_gear[0]

    if gear_was_mentioned:

        return "none"

    return "none"


# =====================================================
# 8. NLP INCIDENT PREDICTION
# =====================================================

def predict_incident(report):

    (
        vectorizer,
        species_model,
        condition_model,
        gear_model,
        urgency_model
    ) = load_nlp_models()

    # ---------------------------------------------
    # 1. MACHINE LEARNING PREDICTIONS
    # ---------------------------------------------

    cleaned_report = clean_text(report)

    report_vector = vectorizer.transform(
        [cleaned_report]
    )

    species_probabilities = species_model.predict_proba(
        report_vector
    )[0]

    max_species_probability = max(
        species_probabilities
    )

    predicted_species = species_model.classes_[
        species_probabilities.argmax()
    ]

    SPECIES_CONFIDENCE_THRESHOLD = 0.40

    if max_species_probability < SPECIES_CONFIDENCE_THRESHOLD:

        predicted_species = "unknown"

    predicted_condition = condition_model.predict(
        report_vector
    )[0]

    predicted_gear = gear_model.predict(
        report_vector
    )[0]

    predicted_urgency = urgency_model.predict(
        report_vector
    )[0]

    text = report.lower()

    # ---------------------------------------------
    # 2. DEAD ANIMAL DETECTION
    # ---------------------------------------------

    mentions_dead = bool(re.search(
        r"\b(dead|deceased|died|lifeless)\b",
        text
    ))

    # ---------------------------------------------
    # 3. INJURY DETECTION
    # ---------------------------------------------

    injury_terms = (
        r"(?:injured|injury|injuries|wound|wounds|"
        r"wounded|bleeding|bleed|fracture|"
        r"broken fin|embedded hook|"
        r"hook\s+embedded|hook\s+lodged|"
        r"hook\s+stuck|hook\s+piercing)"
    )

    injury_clauses = re.split(
        r"\b(?:but|however|although|whereas)\b|[.!?;]",
        text
    )

    mentions_injury = False

    negative_injury_pattern = (
        r"\b(?:"
        r"no\s+(?:visible\s+)?"
        r"(?:signs?\s+of\s+)?"
        r"(?:injuries|injury|wounds?|bleeding|bleed)"
        r"(?:\s*,\s*(?:and\s+)?"
        r"(?:injuries|injury|wounds?|bleeding|bleed))*"
        r"|"
        r"without\s+(?:any\s+)?(?:visible\s+)?"
        r"(?:injuries|injury|wounds?|bleeding|bleed)"
        r"|"
        r"no\s+evidence\s+of\s+"
        r"(?:injuries|injury|wounds?|bleeding|bleed)"
        r")\b"
    )

    for clause in injury_clauses:

        clause = clause.strip()

        if not clause:
            continue

        has_injury_term = bool(
            re.search(
                rf"\b{injury_terms}\b",
                clause
            )
        )

        if not has_injury_term:
            continue

        has_negative_injury = bool(
            re.search(
                negative_injury_pattern,
                clause
            )
        )

        if not has_negative_injury:

            mentions_injury = True

            break

    # ---------------------------------------------
    # 4. STRANDING DETECTION
    # ---------------------------------------------

    mentions_stranded = bool(re.search(
        r"\b(stranded|beached|washed ashore)\b|"
        r"\bunable\s+to\s+(?:return|get\s+back)\s+"
        r"(?:to\s+)?(?:the\s+)?(?:ocean|sea|water)\b|"
        r"\bcannot\s+(?:return|get\s+back)\s+"
        r"(?:to\s+)?(?:the\s+)?(?:ocean|sea|water)\b|"
        r"\bcan't\s+(?:return|get\s+back)\s+"
        r"(?:to\s+)?(?:the\s+)?(?:ocean|sea|water)\b|"
        r"\bunable\s+to\s+reach\s+(?:the\s+)?"
        r"(?:ocean|sea|water)\b|"
        r"\bstuck\s+on\s+(?:the\s+)?(?:beach|shore)\b",
        text
    ))

    mentions_healthy = bool(re.search(
        r"\b(healthy|swimming normally|normal swimming|"
        r"no visible injuries|no injuries|uninjured)\b",
        text
    ))

    # ---------------------------------------------
    # 5. NEGATIVE ENTANGLEMENT DETECTION
    # ---------------------------------------------

    negative_entanglement = bool(re.search(
        r"\b(?:"
        r"not\s+(?:trapped|entangled|caught|wrapped|attached|"
        r"tangled|touching|embedded|hooked)"
        r"|without\s+(?:any\s+)?entanglement"
        r"|free\s+from\s+entanglement"
        r"|no\s+entanglement"
        r"|no\s+(?:(?:visible\s+)?"
        r"(?:wounds?|injuries|bleeding|entanglement)"
        r"[\s,]*(?:(?:and|or)\s+)?){1,6}"
        r")\b",
        text
    ))

    # ---------------------------------------------
    # 6. POSITIVE ENTANGLEMENT DETECTION
    # ---------------------------------------------

    mentions_entangled = bool(re.search(
        r"\b(entangled|entanglement|tangled|trapped|caught|snared)\b|"
        r"\bwrapped\s+around\b|"
        r"\b(?:net|nets|rope|ropes|fishing line|fishing net)\b"
        r"(?:\s+\w+){0,3}\s+"
        r"(?:attached|wrapped|caught|trapped|entangled|tangled)\b|"
        r"\b(?:attached|wrapped|caught|trapped|entangled|tangled)\b"
        r"(?:\s+\w+){0,5}\s+"
        r"\b(?:net|nets|rope|ropes|fishing line|fishing net)\b",
        text
    ))

    # ---------------------------------------------
    # 7. CONDITION CORRECTION
    # ---------------------------------------------

    if mentions_dead:

        predicted_condition = "dead"

    elif negative_entanglement:

        if mentions_injury:

            predicted_condition = "injured"

        elif mentions_stranded:

            predicted_condition = "stranded"

        elif mentions_healthy:

            predicted_condition = "healthy"

    elif mentions_entangled:

        predicted_condition = "entangled"

    elif mentions_injury:

        predicted_condition = "injured"

    elif mentions_stranded:

        predicted_condition = "stranded"

    elif mentions_healthy:

        predicted_condition = "healthy"

    # ---------------------------------------------
    # 8. FISHING GEAR CORRECTION
    # ---------------------------------------------

    predicted_gear = detect_attached_fishing_gear(
        report,
        predicted_gear
    )

    # ---------------------------------------------
    # 9. URGENCY CORRECTION
    # ---------------------------------------------

    explicit_danger = (
        mentions_dead
        or mentions_injury
        or mentions_stranded
        or predicted_condition in (
            "dead",
            "injured",
            "stranded",
            "entangled"
        )
        or predicted_gear != "none"
    )

    if (
        mentions_healthy
        and predicted_condition == "healthy"
        and predicted_gear == "none"
        and not explicit_danger
    ):

        predicted_urgency = "low"

    return (
        predicted_species,
        predicted_condition,
        predicted_gear,
        predicted_urgency
    )


# =====================================================
# 9. LOAD RAG COMPONENTS
# =====================================================

@st.cache_resource
def load_rag_components():

    vector_db, rag_chain, retrieval_k = initialize_rag()

    return vector_db, rag_chain, retrieval_k


# =====================================================
# 10. YOLO DETECTION HELPER
# =====================================================

def detect_marine_animal(image):

    model = load_yolo_model()

    results = model.predict(
        source=image,
        conf=0.25,
        verbose=False
    )

    result = results[0]

    detections = []

    for box in result.boxes:

        class_id = int(box.cls[0])

        confidence = float(box.conf[0])

        species_name = model.names[class_id]

        detections.append({
            "species": species_name,
            "confidence": confidence
        })

    # Select the highest-confidence detection.
    best_detection = (
        max(
            detections,
            key=lambda x: x["confidence"]
        )
        if detections
        else None
    )

    # Only accept a detection that reaches the
    # application confidence threshold.
    if (
        best_detection is not None
        and best_detection["confidence"] >= YOLO_CONFIDENCE_THRESHOLD
    ):

        accepted_species = best_detection["species"]

    else:

        accepted_species = None

    annotated_image = result.plot()

    return (
        accepted_species,
        best_detection,
        annotated_image,
        detections
    )


# =====================================================
# 11. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🌊 ShoreSense AI")

st.sidebar.caption(
    "Marine Stranding & Bycatch Triage"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Marine Animal Detection",
        "Incident Report Analysis",
        "Rescue Guidance",
        "Integrated Triage"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "AI-assisted Marine Wildlife Assessment"
)


# =====================================================
# 12. HOME PAGE
# =====================================================

if page == "Home":

    st.markdown(
        '<div class="main-title">🌊 ShoreSense AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Marine Stranding & Bycatch Triage using '
        'Object Detection, NLP and RAG'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Welcome to ShoreSense AI")

    st.write("""
    ShoreSense AI is an intelligent marine wildlife assistance
    system designed to support the identification and preliminary
    assessment of marine animal stranding and fishing gear entanglement.

    The application integrates three Artificial Intelligence technologies.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("🐬 Computer Vision")

        st.write("""
        YOLOv8 detects and identifies six supported marine
        animal species from uploaded images.
        """)

    with col2:

        st.subheader("📝 Natural Language Processing")

        st.write("""
        Machine learning models analyze relevant marine wildlife
        incident reports and predict species, condition,
        fishing gear and urgency.
        """)

    with col3:

        st.subheader("📚 Retrieval-Augmented Generation")

        st.write("""
        RAG retrieves relevant information from the marine
        knowledge database to generate context-grounded guidance.
        """)

    st.divider()

    st.subheader("Supported Marine Species")

    species = [
        "Bottlenose Dolphin",
        "Green Turtle",
        "Hammerhead Shark",
        "Hawaiian Monk Seal",
        "North Atlantic Right Whale",
        "Whale Shark"
    ]

    cols = st.columns(3)

    for i, animal in enumerate(species):

        with cols[i % 3]:

            st.info(f"🐾 {animal}")

    st.divider()

    st.caption(
        "ShoreSense AI | Academic Project | "
        "AI-assisted preliminary triage, "
        "not an official rescue service."
    )


# =====================================================
# 13. MARINE ANIMAL DETECTION - YOLOv8
# =====================================================

elif page == "Marine Animal Detection":

    st.title("🐬 Marine Animal Detection")

    st.write("""
    Upload a marine animal image to identify its species
    using the trained ShoreSense YOLOv8 model.
    """)

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Marine Animal Image",
        type=["jpg", "jpeg", "png"],
        key="yolo_image"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption="Input Marine Animal Image",
            use_container_width=True
        )

        if st.button(
            "🔍 Detect Marine Animal",
            use_container_width=True
        ):

            try:

                with st.spinner("Detecting marine animal..."):

                    (
                        accepted_species,
                        best_detection,
                        annotated_image,
                        detections
                    ) = detect_marine_animal(image)

                st.divider()

                st.subheader("Detection Results")

                st.image(
                    annotated_image,
                    channels="BGR",
                    caption="YOLOv8 Detection Output",
                    use_container_width=True
                )

                if best_detection is None:

                    st.warning(
                        "No supported marine animal was detected. "
                        "Please try another image."
                    )

                elif accepted_species is None:

                    st.warning(
                        "A possible object was detected, but its "
                        "confidence is below the 60% application "
                        "threshold. Species identification is uncertain."
                    )

                    st.write(
                        "Possible species: "
                        f"{best_detection['species'].replace('_', ' ').title()}"
                    )

                    st.write(
                        f"Detection confidence: "
                        f"{best_detection['confidence']:.2%}"
                    )

                else:

                    st.success(
                        f"Detected Species: "
                        f"{accepted_species.replace('_', ' ').title()}"
                    )

                    st.write(
                        f"Detection Confidence: "
                        f"{best_detection['confidence']:.2%}"
                    )

                    st.subheader("All Detected Objects")

                    for index, detection in enumerate(detections):

                        st.write(
                            f"**Detection {index + 1}: "
                            f"{detection['species'].replace('_', ' ').title()}**"
                        )

                        st.write(
                            f"Confidence: {detection['confidence']:.2%}"
                        )

            except Exception as e:

                st.error(
                    f"Detection failed: {str(e)}"
                )


# =====================================================
# 14. INCIDENT REPORT ANALYSIS - NLP
# =====================================================

elif page == "Incident Report Analysis":

    st.title("📝 Incident Report Analysis")

    st.write("""
    Enter a marine wildlife incident report.
    The NLP models will predict the species, condition,
    fishing gear and urgency.
    """)

    st.divider()

    report = st.text_area(
        "Enter Incident Description",
        placeholder=(
            "Example: A turtle is struggling because "
            "a fishing net is wrapped around its body."
        ),
        height=150
    )

    if st.button(
        "🔍 Analyze Incident Report",
        use_container_width=True
    ):

        if not report.strip():

            st.warning("Please enter an incident report.")

        elif not is_marine_incident(report):

            st.warning(
                "No marine wildlife incident was identified "
                "in the report. NLP predictions have been skipped."
            )

            st.info(
                "Please enter a report describing a marine animal "
                "or a marine wildlife incident to use NLP analysis."
            )

        else:

            try:

                with st.spinner("Analyzing incident report..."):

                    (
                        predicted_species,
                        predicted_condition,
                        predicted_gear,
                        predicted_urgency
                    ) = predict_incident(report)

                st.divider()

                st.subheader("Incident Analysis Results")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted Species",
                        predicted_species.replace("_", " ").title()
                    )

                    st.metric(
                        "Animal Condition",
                        predicted_condition.replace("_", " ").title()
                    )

                with col2:

                    st.metric(
                        "Fishing Gear",
                        predicted_gear.replace("_", " ").title()
                    )

                    st.metric(
                        "Urgency Level",
                        predicted_urgency.upper()
                    )

                if predicted_urgency.lower() == "high":

                    st.error(
                        "High urgency predicted. "
                        "Contact the appropriate local marine "
                        "wildlife rescue authority promptly."
                    )

                elif predicted_urgency.lower() == "medium":

                    st.warning(
                        "Medium urgency predicted. "
                        "Seek advice from qualified wildlife responders."
                    )

                else:

                    st.success(
                        "Low urgency predicted. "
                        "Continue monitoring from a safe distance "
                        "and seek expert advice if needed."
                    )

                st.caption(
                    "Predictions are AI-generated preliminary assessments, "
                    "not confirmed diagnoses or official rescue instructions."
                )

            except Exception as e:

                st.error(
                    f"NLP analysis failed: {str(e)}"
                )


# =====================================================
# 15. RESCUE GUIDANCE - RAG
# =====================================================

elif page == "Rescue Guidance":

    st.title("📚 Marine Rescue Guidance")

    st.write("""
    Ask questions about marine animal stranding,
    fishing gear entanglement and conservation guidance.

    ShoreSense retrieves information from its marine
    knowledge database and generates context-grounded answers.
    """)

    st.divider()

    species_options = {
        "General Guidance": None,
        "Bottlenose Dolphin": "bottlenose_dolphin",
        "Green Turtle": "green_turtle",
        "Hammerhead Shark": "hammerhead_shark",
        "Hawaiian Monk Seal": "hawaiian_monk_seal",
        "North Atlantic Right Whale": "north_atlantic_right_whale",
        "Whale Shark": "whale_shark"
    }

    selected_species = st.selectbox(
        "Select Marine Species",
        list(species_options.keys())
    )

    question = st.text_area(
        "Enter Your Question",
        placeholder=(
            "Example: What should people do when "
            "they find a green turtle entangled in fishing gear?"
        ),
        height=120
    )

    if st.button(
        "🔍 Get Rescue Guidance",
        use_container_width=True
    ):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner(
                    "Retrieving information and generating guidance..."
                ):

                    vector_db, rag_chain, retrieval_k = (
                        load_rag_components()
                    )

                    selected_species_code = species_options[
                        selected_species
                    ]

                    rag_result = ask_shoresense_final(
                        question=question,
                        species=selected_species_code,
                        vector_db=vector_db,
                        rag_chain=rag_chain,
                        k=retrieval_k
                    )

                st.divider()

                st.subheader("Generated Rescue Guidance")

                st.markdown(rag_result["answer"])

                sources = rag_result.get("sources", [])

                if sources:

                    st.subheader("Retrieved Sources")

                    for source in sources:

                        st.write(f"📄 {source}")

                else:

                    st.info(
                        "No source documents were returned."
                    )

                st.caption(
                    "Educational, AI-generated guidance based on "
                    "the available knowledge base. This is not an "
                    "official rescue instruction or substitute for "
                    "qualified local wildlife responders. "
                    "Some source recommendations are region-specific."
                )

            except Exception as e:

                st.error(
                    f"RAG guidance failed: {str(e)}"
                )



# =====================================================
# 16. INTEGRATED TRIAGE
# =====================================================

elif page == "Integrated Triage":

    st.title("🔍 Integrated Marine Triage")

    st.write("""
    Upload a marine animal image and enter an incident report.

    ShoreSense combines Computer Vision, NLP and RAG
    to provide a preliminary marine wildlife triage assessment.
    """)

    st.divider()

    # ---------------------------------------------
    # INPUT SECTION
    # ---------------------------------------------

    st.subheader("1. Incident Information")

    uploaded_image = st.file_uploader(
        "Upload Marine Animal Image",
        type=["jpg", "jpeg", "png"],
        key="integrated_image"
    )

    incident_report = st.text_area(
        "Enter Incident Report",
        placeholder=(
            "Example: A green turtle was found near the shore "
            "with a fishing net wrapped around its body."
        ),
        height=130,
        key="integrated_report"
    )

    analyze_button = st.button(
        "🚀 Run Integrated Triage",
        use_container_width=True
    )

    if analyze_button:

        if uploaded_image is None:

            st.warning("Please upload a marine animal image.")

        elif not incident_report.strip():

            st.warning("Please enter an incident report.")

        else:

            try:

                # =====================================
                # STEP 1: COMPUTER VISION
                # =====================================

                st.divider()

                st.subheader("2. Computer Vision Analysis")

                with st.spinner("Detecting marine animal..."):

                    image = Image.open(
                        uploaded_image
                    ).convert("RGB")

                    (
                        cv_species,
                        best_detection,
                        annotated_image,
                        all_detections
                    ) = detect_marine_animal(image)

                st.image(
                    annotated_image,
                    channels="BGR",
                    caption="YOLOv8 Detection Result",
                    use_container_width=True
                )

                cv_confidence = (
                    best_detection["confidence"]
                    if best_detection is not None
                    else None
                )

                if best_detection is None:

                    st.warning(
                        "No supported marine animal was detected "
                        "in the uploaded image."
                    )

                elif cv_species is None:

                    st.warning(
                        "A possible marine animal was detected, "
                        "but confidence is below the 60% threshold. "
                        "Species identification is uncertain."
                    )

                    st.write(
                        "Possible Species: "
                        f"{best_detection['species'].replace('_', ' ').title()}"
                    )

                    st.write(
                        f"Detection Confidence: {cv_confidence:.2%}"
                    )

                else:

                    st.success(
                        f"Detected Species: "
                        f"{cv_species.replace('_', ' ').title()}"
                    )

                    st.write(
                        f"Detection Confidence: {cv_confidence:.2%}"
                    )

                # =====================================
                # STEP 2: NLP ANALYSIS
                # =====================================

                st.divider()

                st.subheader("3. NLP Incident Report Analysis")

                nlp_valid = is_marine_incident(
                    incident_report
                )

                if nlp_valid:

                    with st.spinner(
                        "Analyzing incident report..."
                    ):

                        (
                            nlp_species,
                            nlp_condition,
                            nlp_gear,
                            nlp_urgency
                        ) = predict_incident(incident_report)

                    col1, col2 = st.columns(2)

                    with col1:

                        st.metric(
                            "NLP Species",
                            nlp_species.replace("_", " ").title()
                        )

                        st.metric(
                            "Condition Prediction",
                            nlp_condition.replace("_", " ").title()
                        )

                    with col2:

                        st.metric(
                            "Fishing Gear Prediction",
                            nlp_gear.replace("_", " ").title()
                        )

                        st.metric(
                            "Urgency Prediction",
                            nlp_urgency.upper()
                        )

                    if nlp_urgency.lower() == "high":

                        st.error(
                            "High urgency predicted. "
                            "Seek assistance from qualified "
                            "local wildlife responders."
                        )

                    elif nlp_urgency.lower() == "medium":

                        st.warning(
                            "Medium urgency predicted. "
                            "Further assessment is recommended."
                        )

                    else:

                        st.success(
                            "Low urgency predicted by the NLP model."
                        )

                    st.caption(
                        "The condition, fishing gear and urgency "
                        "values are machine-learning predictions "
                        "with limited rule-based corrections. "
                        "They are not confirmed incident facts."
                    )

                else:

                    nlp_species = "unknown"
                    nlp_condition = "not_applicable"
                    nlp_gear = "not_applicable"
                    nlp_urgency = "not_applicable"

                    st.warning(
                        "No marine wildlife incident was identified "
                        "in the report. NLP predictions have been skipped."
                    )

                # =====================================
                # STEP 3: CV + NLP COMPARISON
                # =====================================

                st.divider()

                st.subheader("4. Species Consistency Check")

                species_mismatch = False
                species_status = "unavailable"

                if not nlp_valid:

                    species_status = "report_invalid"

                    st.info(
                        "Species comparison is unavailable because "
                        "the incident report did not pass the "
                        "marine wildlife relevance check."
                    )

                elif cv_species is None:

                    if nlp_species != "unknown":

                        species_status = "nlp_only"

                        st.warning(
                            "The image did not produce a reliable "
                            "species detection. The NLP species "
                            "prediction is available but requires "
                            "manual verification."
                        )

                    else:

                        species_status = "unknown"

                        st.info(
                            "Neither model provided a reliable "
                            "species identification."
                        )

                elif nlp_species == "unknown":

                    # Unknown is inconclusive, NOT a mismatch.

                    species_status = "cv_only"

                    st.info(
                        "The NLP model could not identify the species. "
                        "The CV prediction is available, but manual "
                        "verification is recommended."
                    )

                    st.write(
                        f"CV Prediction: "
                        f"{cv_species.replace('_', ' ').title()}"
                    )

                    st.write(
                        "NLP Prediction: Unknown"
                    )

                elif cv_species == nlp_species:

                    species_status = "match"

                    st.success(
                        "CV and NLP species predictions match."
                    )

                else:

                    species_mismatch = True
                    species_status = "mismatch"

                    st.warning(
                        "CV and NLP species predictions do not match. "
                        "Please verify the animal species manually."
                    )

                    st.write(
                        f"CV Prediction: "
                        f"{cv_species.replace('_', ' ').title()}"
                    )

                    st.write(
                        f"NLP Prediction: "
                        f"{nlp_species.replace('_', ' ').title()}"
                    )

                # =====================================
                # STEP 4: SELECT RAG SPECIES
                # =====================================

                st.divider()

                st.subheader("5. RAG-Based Rescue Guidance")

                if species_mismatch:

                    rag_species = None

                elif cv_species is not None and nlp_valid:

                    # CV species is used when NLP is unknown
                    # or when both predictions agree.

                    rag_species = cv_species

                elif cv_species is not None and not nlp_valid:

                    rag_species = cv_species

                elif nlp_valid and nlp_species != "unknown":

                    rag_species = nlp_species

                else:

                    rag_species = None

                # =====================================
                # STEP 5: GENERATE RAG GUIDANCE
                # =====================================

                if not nlp_valid and cv_species is None:

                    st.info(
                        "RAG rescue guidance was skipped because "
                        "neither the incident report nor the image "
                        "provided a reliable marine wildlife identification."
                    )

                    rag_generated = False

                else:

                    rag_generated = True

                    with st.spinner(
                        "Retrieving relevant marine knowledge..."
                    ):

                        vector_db, rag_chain, retrieval_k = (
                            load_rag_components()
                        )

                        # ---------------------------------
                        # CASE A: GENUINE SPECIES CONFLICT
                        # ---------------------------------

                        if species_mismatch:

                            rag_question = f"""
                            Original incident report:

                            {incident_report}

                            IMPORTANT SAFETY INSTRUCTIONS:

                            The CV and NLP species predictions conflict.

                            Treat both species predictions as unverified.

                            Do not assume that either predicted species
                            is correct.

                            Do not provide species-specific rescue
                            instructions.

                            Do not treat NLP condition, gear or urgency
                            predictions as confirmed facts.

                            Provide only general marine wildlife
                            public safety precautions.

                            Recommend keeping a safe distance,
                            avoiding handling or moving the animal,
                            staying out of the water and contacting
                            qualified local wildlife or fisheries
                            authorities.

                            Do not invent contact numbers or procedures.

                            Clearly identify recommendations that are
                            specific to a particular region.

                            Use only the retrieved knowledge.
                            """

                            rag_species = None

                        # ---------------------------------
                        # CASE B: VALID MARINE INCIDENT
                        # ---------------------------------

                        elif nlp_valid:

                            rag_question = f"""
                            Original incident report provided by the user:

                            {incident_report}

                            CV species prediction:
                            {cv_species if cv_species else "Not reliably detected"}

                            NLP species prediction:
                            {nlp_species}

                            Predicted condition:
                            {nlp_condition}

                            Predicted fishing gear:
                            {nlp_gear}

                            Predicted urgency:
                            {nlp_urgency}

                            IMPORTANT INSTRUCTIONS:

                            Use the original incident report as the
                            primary description of the incident.

                            If the NLP species is unknown but a reliable
                            CV species prediction is available, use the
                            CV species only as a provisional identification.

                            Do not claim that CV and NLP predictions match
                            when the NLP species is unknown.

                            NLP condition, fishing gear and urgency
                            predictions are unverified model outputs.

                            Do not treat these predictions as confirmed facts.

                            Pay attention to explicit negative statements
                            in the original incident report.

                            Do not assume that an animal is entangled
                            if the original report explicitly says that
                            it is not caught in fishing gear.

                            Do not invent injuries, fishing gear involvement
                            or other incident details.

                            Provide cautious public safety guidance based
                            only on the retrieved knowledge and original
                            incident description.

                            Do not provide instructions for physically
                            handling, moving or rescuing the animal.

                            Do not invent contact numbers or procedures.

                            Clearly identify location-specific guidance.
                            """

                        # ---------------------------------
                        # CASE C: IMAGE ONLY
                        # ---------------------------------

                        else:

                            rag_question = f"""
                            The image analysis produced a reliable
                            prediction of:

                            {cv_species.replace('_', ' ')}

                            The incident report did not pass the
                            marine wildlife relevance check.

                            Do not assume that the incident report
                            describes the detected animal.

                            Provide cautious general safety guidance
                            relevant to the detected species, based
                            only on the retrieved knowledge.

                            Do not invent contact numbers or procedures.

                            Clearly identify location-specific guidance.
                            """

                    rag_result = ask_shoresense_final(
                        question=rag_question,
                        species=rag_species,
                        vector_db=vector_db,
                        rag_chain=rag_chain,
                        k=retrieval_k
                    )

                    st.markdown(
                        rag_result["answer"]
                    )

                    sources = rag_result.get(
                        "sources",
                        []
                    )

                    if sources:

                        st.subheader(
                            "Retrieved Knowledge Sources"
                        )

                        for source in sources:

                            st.write(f"📄 {source}")

                    else:

                        st.info(
                            "No source documents were returned."
                        )

                    if species_mismatch:

                        st.warning(
                            "General guidance was requested because "
                            "the CV and NLP species predictions conflict. "
                            "Do not rely on species-specific guidance "
                            "until the animal is manually verified."
                        )

                    elif species_status == "cv_only":

                        st.info(
                            "Species-specific guidance was selected "
                            "using the CV prediction because the NLP "
                            "species was unknown. Manual verification "
                            "is still recommended."
                        )
            except Exception as e:

                st.error(
                    f"Integrated triage failed: {str(e)}"
                )
