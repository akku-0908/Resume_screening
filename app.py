import streamlit as st
import pickle
import re
import PyPDF2
import docx
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


# -----------------------------
# Skill List
# -----------------------------
SKILLS = [
    "python", "java", "c++", "sql", "mysql", "mongodb",
    "machine learning", "deep learning", "natural language processing",
    "computer vision", "data analysis", "data visualization",
    "pandas", "numpy", "matplotlib", "seaborn", "scikit-learn",
    "tensorflow", "keras", "pytorch", "statistics",
    "html", "css", "javascript", "react", "node.js",
    "flask", "django", "fastapi", "streamlit",
    "docker", "kubernetes", "jenkins", "git", "github",
    "aws", "azure", "linux", "rest api",
    "power bi", "tableau", "excel",
    "selenium", "manual testing", "automation testing",
    "hadoop", "spark", "hive", "etl",
    "autocad", "staad pro", "revit",
    "recruitment", "screening", "onboarding",
    "business analysis", "project management"
]


# -----------------------------
# Load Trained Classifier
# -----------------------------
@st.cache_resource
def load_classifier():
    with open("resume_classifier.pkl", "rb") as f:
        return pickle.load(f)


classifier = load_classifier()


# -----------------------------
# Load BERT Model
# -----------------------------
@st.cache_resource
def load_bert_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


bert_model = load_bert_model()


# -----------------------------
# Precompute Skill Embeddings
# -----------------------------
@st.cache_resource
def get_skill_embeddings():
    return bert_model.encode(SKILLS)


skill_embeddings = get_skill_embeddings()


# -----------------------------
# Text Cleaning
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9+#. ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# -----------------------------
# File Text Extraction
# -----------------------------
def extract_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + " "

    return text


def extract_docx(file):
    document = docx.Document(file)
    text = ""

    for para in document.paragraphs:
        text += para.text + " "

    return text


def extract_uploaded_resume(file):
    file_type = file.name.split(".")[-1].lower()

    if file_type == "pdf":
        return extract_pdf(file)

    elif file_type == "docx":
        return extract_docx(file)

    elif file_type == "txt":
        return file.read().decode("utf-8")

    else:
        return ""


# -----------------------------
# BERT Skill Extraction
# -----------------------------
def extract_skills_bert(text, threshold=0.38):
    text = clean_text(text)

    if text.strip() == "":
        return []

    text_embedding = bert_model.encode([text])

    similarities = cosine_similarity(text_embedding, skill_embeddings)[0]

    found_skills = []

    for skill, score in zip(SKILLS, similarities):
        if score >= threshold:
            found_skills.append(skill)

    return sorted(set(found_skills))


# -----------------------------
# ATS Similarity Score
# -----------------------------
def calculate_ats_score(resume_text, job_description):
    resume_text = clean_text(resume_text)
    job_description = clean_text(job_description)

    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([resume_text, job_description])

    score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

    return round(score * 100, 2)


# -----------------------------
# Skill Match Score
# -----------------------------
def calculate_skill_match(resume_skills, jd_skills):
    if len(jd_skills) == 0:
        return 0, set()

    matched_skills = set(resume_skills).intersection(set(jd_skills))

    score = round((len(matched_skills) / len(jd_skills)) * 100, 2)

    return score, matched_skills


# -----------------------------
# Candidate Decision
# -----------------------------
def get_decision(score):
    if score >= 75:
        return "Strong Match"
    elif score >= 50:
        return "Average Match"
    else:
        return "Weak Match"


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Resume Screening System")
st.write("Resume Category Prediction + BERT Skill Extraction + ATS Matching")

st.sidebar.header("Project Features")
st.sidebar.write("""
- Resume category prediction
- Resume and JD matching
- BERT-based semantic skill extraction
- ATS-style scoring
- Missing skill detection
- Candidate decision
""")

uploaded_file = st.file_uploader(
    "Upload Resume",
    type=["pdf", "docx", "txt"]
)

job_description = st.text_area(
    "Paste Job Description",
    height=250
)

threshold = st.sidebar.slider(
    "BERT Skill Similarity Threshold",
    min_value=0.20,
    max_value=0.70,
    value=0.38,
    step=0.01
)

if st.button("Analyze Resume"):

    if uploaded_file is None:
        st.error("Please upload a resume.")
        st.stop()

    if job_description.strip() == "":
        st.error("Please paste a job description.")
        st.stop()

    resume_text = extract_uploaded_resume(uploaded_file)

    if resume_text.strip() == "":
        st.error("Could not extract text from the resume.")
        st.stop()

    cleaned_resume = clean_text(resume_text)
    cleaned_jd = clean_text(job_description)

    predicted_category = classifier.predict([cleaned_resume])[0]

    resume_skills = extract_skills_bert(cleaned_resume, threshold)
    jd_skills = extract_skills_bert(cleaned_jd, threshold)

    ats_score = calculate_ats_score(cleaned_resume, cleaned_jd)

    skill_score, matched_skills = calculate_skill_match(
        resume_skills,
        jd_skills
    )

    final_score = round((ats_score * 0.7) + (skill_score * 0.3), 2)

    decision = get_decision(final_score)

    col1, col2, col3 = st.columns(3)

    col1.metric("Predicted Category", predicted_category)
    col2.metric("ATS Similarity Score", f"{ats_score}%")
    col3.metric("Final Score", f"{final_score}%")

    st.subheader("Candidate Decision")
    st.success(decision)

    st.subheader("Resume Skills Detected by BERT")
    st.write(", ".join(resume_skills) if resume_skills else "No skills detected")

    st.subheader("Job Description Skills Detected by BERT")
    st.write(", ".join(jd_skills) if jd_skills else "No skills detected")

    st.subheader("Matched Skills")
    st.write(", ".join(matched_skills) if matched_skills else "No matched skills")

    missing_skills = set(jd_skills) - set(resume_skills)

    st.subheader("Missing Skills")
    st.write(", ".join(missing_skills) if missing_skills else "No missing skills")

    with st.expander("View Extracted Resume Text"):
        st.write(resume_text)