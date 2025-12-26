# Quora Duplicate Question Checker

A web application to detect duplicate questions using machine learning and natural language processing.

## Features
- Real-time duplicate question detection
- Confidence scores and probability breakdown
- Text similarity analysis
- Clean and intuitive interface

## Project Structure
```
├── app.py                  # Streamlit web application
├── model.pkl              # Trained Random Forest model
├── cv.pkl                 # CountVectorizer for text processing
├── training_notebook.ipynb # Model training process (add your notebook)
├── requirements.txt       # Python dependencies
└── README.md             # Project documentation
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/quora-duplicate-checker.git
cd quora-duplicate-checker
```

2. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## How It Works

1. Enter two questions in the text areas
2. Click "Analyze Questions"
3. The system analyzes the questions using:
   - CountVectorizer for text feature extraction
   - 23 engineered features (word count, similarity metrics, etc.)
   - Random Forest Classifier for prediction
4. View results with confidence scores and similarity metrics

## Model Details
- **Algorithm:** Random Forest Classifier
- **Features:** 6022 total features
  - 3000 features from Question 1 (Bag of Words)
  - 3000 features from Question 2 (Bag of Words)
  - 22 engineered features (length, word overlap, similarity scores, etc.)
- **Dataset:** Quora Question Pairs

## Training

See `training_notebook.ipynb` for the complete model training process, including:
- Data preprocessing
- Feature engineering
- Model training and evaluation
- Model serialization

## Technologies Used
- Python
- Streamlit
- Scikit-learn
- NumPy
- SciPy
