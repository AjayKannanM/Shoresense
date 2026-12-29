# 🌊 ShoreSense AI
### Marine Stranding & Bycatch Triage using Object Detection, NLP and Retrieval-Augmented Generation (RAG)

## 📌 Project Overview

ShoreSense AI is an AI-powered marine wildlife assessment and triage system designed to assist in identifying marine animals, analysing incident reports, and providing safety-focused rescue guidance.

The system integrates three major AI technologies:

- **Computer Vision:** Detects and identifies marine animal species from uploaded images using YOLOv8.
- **Natural Language Processing (NLP):** Analyses incident descriptions and predicts species, animal condition, fishing gear involvement, and urgency level using Machine Learning.
- **Retrieval-Augmented Generation (RAG):** Retrieves information from marine conservation documents and generates context-grounded guidance using a Large Language Model (LLM).

The project aims to support preliminary marine wildlife incident assessment and public awareness. It is an educational AI-assisted system and does not replace qualified wildlife rescuers or official authorities.

## ✨ Key Features

### 1. Marine Animal Detection
- Upload an image of a marine animal.
- Detects marine species using a trained YOLOv8 model.
- Displays the predicted species and detection confidence.

### 2. Incident Report Analysis
- Accepts incident descriptions in natural language.
- Uses TF-IDF vectorization and Logistic Regression models.
- Predicts:
  - Marine species
  - Animal condition
  - Fishing gear involvement
  - Urgency level

### 3. RAG-Based Rescue Guidance
- Retrieves relevant information from marine conservation documents.
- Generates answers using retrieved knowledge and an LLM.
- Provides source-grounded safety and conservation guidance.
- Avoids inventing rescue contact information.

### 4. Integrated Triage
- Combines Computer Vision and NLP predictions.
- Checks species consistency between both modules.
- Uses the available species information to retrieve relevant guidance.
- Presents an integrated preliminary assessment.

## 🐬 Supported Marine Species

The Computer Vision and NLP modules support six marine species:

1. Bottlenose Dolphin
2. Green Turtle
3. Hammerhead Shark
4. Hawaiian Monk Seal
5. North Atlantic Right Whale
6. Whale Shark

## 🛠️ Technologies Used

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | YOLOv8, Ultralytics |
| Image Processing | OpenCV, Pillow |
| NLP | Scikit-learn, TF-IDF |
| Machine Learning | Logistic Regression |
| Model Storage | Joblib, Pickle |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embeddings | Sentence Transformers |
| Large Language Model | Groq API |
| User Interface | Streamlit |
| Data Processing | Pandas, NumPy |

## 📂 Project Structure

```text
ShoreSense/
│
├── ComputerVision/
│   └── YOLO_Results/
│       └── ShoreSense_YOLOv8n/
│           └── weights/
│               └── best.pt
│
├── NLP/
│   └── saved_models_retrained/
│       ├── tfidf_vectorizer.pkl
│       ├── species_model.pkl
│       ├── condition_model.pkl
│       ├── gear_model.pkl
│       ├── urgency_model.pkl
│       └── nlp_metadata.json
│
├── RAG/
│   ├── chroma_db_final/
│   ├── rag_config_final.json
│   ├── grounded_rag_prompt_final.txt
│   ├── shoresense_rag.py
│   └── __init__.py
│
├── .env
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

*Note: The structure above shows the main application files. Training datasets, notebooks and additional output files may also be present.*

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project directory:

```bash
cd ShoreSense
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure the Groq API Key

Create a `.env` file in the project root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace the placeholder with your own API key.

**Important:** Never upload your `.env` file or expose your API key on GitHub.

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 📊 Model Performance

### Computer Vision – YOLOv8n

| Metric | Validation | Test |
|---|---:|---:|
| Precision | 92.1% | 94.8% |
| Recall | 85.8% | 90.0% |
| mAP@50 | 92.6% | 95.7% |
| mAP@50-95 | 70.4% | 73.6% |

### NLP – Logistic Regression

| Prediction Target | Accuracy | Macro F1-score |
|---|---:|---:|
| Species | 99.3% | 99.0% |
| Condition | 100% | 100% |
| Fishing Gear | 100% | 100% |
| Urgency | 93.0% | 92.5% |

*Note: These are the recorded validation results. Performance on real-world marine incident reports and images may differ. The NLP dataset is synthetic, so its validation scores should not be interpreted as proof of equivalent real-world accuracy.*

## 📚 RAG Knowledge Base

The RAG module uses marine conservation and wildlife guidance documents covering the supported species and general marine wildlife safety.

It uses:

- Sentence Transformers for document embeddings.
- ChromaDB for vector storage and similarity search.
- LangChain for retrieval and LLM integration.
- Groq API for language model responses.

Responses are designed to be grounded in retrieved documents and include source references where available.

## ⚠️ Safety Disclaimer

ShoreSense AI provides preliminary, educational AI-assisted assessments.

- AI predictions may be incorrect.
- Do not approach, touch, feed, move or attempt to rescue stranded or entangled wildlife.
- Do not pull, cut or remove fishing gear or hooks.
- Maintain a safe distance and contact qualified local marine wildlife responders or relevant authorities.
- Always follow official wildlife rescue instructions.

This system is not a substitute for professional wildlife rescue, veterinary assessment or official emergency response.

## 🚀 Future Enhancements

- Expand the marine species dataset.
- Improve performance using real-world incident reports.
- Add multilingual incident report analysis.
- Improve geographic identification of relevant rescue authorities.
- Deploy the application as a publicly accessible web application.
- Integrate additional marine conservation knowledge sources.

## 👨‍💻 Author

**ShoreSense AI – Marine Stranding & Bycatch Triage**

Developed as an AI-based project integrating Computer Vision, Natural Language Processing and Retrieval-Augmented Generation.

---

**Disclaimer:** This project is intended for educational and research purposes.
