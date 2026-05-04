
# Resume Screening App(https://rolematch2.streamlit.app/) 📄🔍

An end-to-end Machine Learning application designed to automate the process of screening resumes. This tool categorizes uploaded resumes into specific job roles using Natural Language Processing (NLP) and a trained classification model.

## 🚀 Features
* **Automated Classification:** Predicts the job category of a resume (e.g., Data Science, Web Designing, Java Developer, etc.).
* **Clean Text Processing:** Built-in NLP pipeline to remove URLs, hashtags, mentions, and special characters from resumes.
* **Web Interface:** Easy-to-use UI built with **Streamlit** for instant file uploading and results.
* **Analysis:** Includes a Jupyter Notebook for model training and exploratory data analysis.

## 🛠️ Project Structure
* `app.py`: The main Streamlit web application.
* `train_model.ipynb`: Jupyter Notebook containing data preprocessing, EDA, and model training logic.
* `Resume.csv`: The dataset used for training and testing.
* `requirements.txt`: List of Python dependencies required to run the project.
* `.gitignore`: Specifies files to be ignored by Git (like `__pycache__` or virtual environments).

## 💻 Tech Stack
* **Language:** Python
* **Libraries:** * `Scikit-learn` (Modeling & Vectorization)
    * `Pandas` & `NumPy` (Data Manipulation)
    * `NLTK` & `Re` (Text Preprocessing)
    * `Streamlit` (Web Framework)

## ⚙️ Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/akku-0908/Resume_screening.git
    cd Resume_screening
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the application:**
    ```bash
    streamlit run app.py
    ```

## 📊 How it Works
1.  **Data Cleaning:** The raw resume text is cleaned using Regex to remove noise.
2.  **Vectorization:** Text is converted into numerical data using `TfidfVectorizer`.
3.  **Model:** A classification algorithm (defined in `train_model.ipynb`) predicts the category based on the features extracted.
4.  **Result:** The predicted category is displayed on the Streamlit dashboard.

---

### Author
**Akku-0908** - [GitHub Profile](https://github.com/akku-0908)
