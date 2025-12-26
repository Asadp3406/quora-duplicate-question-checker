import streamlit as st
import pickle
import re
import numpy as np
from difflib import SequenceMatcher
from scipy.sparse import hstack

# Load the models
@st.cache_resource
def load_models():
    cv = pickle.load(open('cv.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
    return cv, model

cv, model = load_models()

# Helper function to preprocess text
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

# Feature engineering functions
def extract_features(q1, q2):
    """Extract additional features from question pairs"""
    features = []
    
    # Length features
    features.append(len(q1))
    features.append(len(q2))
    features.append(abs(len(q1) - len(q2)))
    
    # Word count features
    q1_words = q1.split()
    q2_words = q2.split()
    features.append(len(q1_words))
    features.append(len(q2_words))
    features.append(abs(len(q1_words) - len(q2_words)))
    
    # Common words
    common_words = len(set(q1_words) & set(q2_words))
    features.append(common_words)
    
    # Total words
    total_words = len(set(q1_words) | set(q2_words))
    features.append(total_words)
    
    # Word share ratio
    if total_words > 0:
        features.append(common_words / total_words)
    else:
        features.append(0)
    
    # First word same
    features.append(1 if q1_words and q2_words and q1_words[0] == q2_words[0] else 0)
    
    # Last word same
    features.append(1 if q1_words and q2_words and q1_words[-1] == q2_words[-1] else 0)
    
    # Character-level features
    q1_chars = set(q1)
    q2_chars = set(q2)
    common_chars = len(q1_chars & q2_chars)
    total_chars = len(q1_chars | q2_chars)
    features.append(common_chars)
    features.append(total_chars)
    if total_chars > 0:
        features.append(common_chars / total_chars)
    else:
        features.append(0)
    
    # Token features
    features.append(len(set(q1_words) - set(q2_words)))  # unique to q1
    features.append(len(set(q2_words) - set(q1_words)))  # unique to q2
    
    # Fuzzy matching
    features.append(SequenceMatcher(None, q1, q2).ratio())
    
    # Average word length
    if q1_words:
        features.append(sum(len(w) for w in q1_words) / len(q1_words))
    else:
        features.append(0)
    
    if q2_words:
        features.append(sum(len(w) for w in q2_words) / len(q2_words))
    else:
        features.append(0)
    
    # Jaccard similarity
    if len(set(q1_words) | set(q2_words)) > 0:
        features.append(len(set(q1_words) & set(q2_words)) / len(set(q1_words) | set(q2_words)))
    else:
        features.append(0)
    
    # Longest common substring length
    features.append(len(longest_common_substring(q1, q2)))
    
    # Length ratio
    if len(q2) > 0:
        features.append(len(q1) / len(q2))
    else:
        features.append(0)
    
    return features

def longest_common_substring(s1, s2):
    """Find longest common substring"""
    m = [[0] * (1 + len(s2)) for _ in range(1 + len(s1))]
    longest, x_longest = 0, 0
    for x in range(1, 1 + len(s1)):
        for y in range(1, 1 + len(s2)):
            if s1[x - 1] == s2[y - 1]:
                m[x][y] = m[x - 1][y - 1] + 1
                if m[x][y] > longest:
                    longest = m[x][y]
                    x_longest = x
            else:
                m[x][y] = 0
    return s1[x_longest - longest: x_longest]

# Page configuration
st.set_page_config(
    page_title="Quora Duplicate Question Checker",
    page_icon="❓",
    layout="wide"
)

# Title and description
st.title("Quora Duplicate Question Checker")
st.markdown("Analyze whether two questions are semantically similar")

# Create two columns for input
col1, col2 = st.columns(2)

with col1:
    st.subheader("Question 1")
    question1 = st.text_area(
        "Enter the first question:",
        height=100,
        placeholder="What is the best way to learn Python?"
    )

with col2:
    st.subheader("Question 2")
    question2 = st.text_area(
        "Enter the second question:",
        height=100,
        placeholder="How can I learn Python effectively?"
    )

# Check button
if st.button("Analyze Questions", type="primary", use_container_width=True):
    if question1.strip() and question2.strip():
        with st.spinner("Analyzing questions..."):
            # Preprocess questions
            q1_processed = preprocess_text(question1)
            q2_processed = preprocess_text(question2)
            
            # Transform questions separately using CountVectorizer
            q1_vec = cv.transform([q1_processed])
            q2_vec = cv.transform([q2_processed])
            
            # Extract additional features
            additional_features = extract_features(q1_processed, q2_processed)
            additional_features = np.array(additional_features).reshape(1, -1)
            
            # Combine all features: q1_vec + q2_vec + additional_features
            features = hstack([q1_vec, q2_vec, additional_features])
            
            # Predict
            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0]
            
            # Calculate similarity score
            similarity = SequenceMatcher(None, q1_processed, q2_processed).ratio()
            
            # Display results
            st.markdown("---")
            st.subheader("Analysis Results")
            
            if prediction == 1:
                st.success("These questions are duplicates")
            else:
                st.info("These questions are not duplicates")
            
            # Show metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Prediction", "Duplicate" if prediction == 1 else "Not Duplicate")
            with col2:
                st.metric("Confidence", f"{max(probability)*100:.1f}%")
            with col3:
                st.metric("Text Similarity", f"{similarity*100:.1f}%")
            
            # Show probability breakdown
            st.markdown("### Probability Breakdown")
            prob_col1, prob_col2 = st.columns(2)
            with prob_col1:
                st.info(f"Not Duplicate: {probability[0]*100:.2f}%")
            with prob_col2:
                st.success(f"Duplicate: {probability[1]*100:.2f}%")
    else:
        st.warning("Please enter both questions to analyze")

# Add sidebar with information
st.sidebar.title("About")
st.sidebar.info(
    """
    This tool detects duplicate questions using natural language processing.
    
    **How it works:**
    1. Enter two questions
    2. The system analyzes semantic similarity
    3. View results with confidence scores
    
    **Technology:** Random Forest Classifier with NLP features
    """
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Example Questions")
st.sidebar.markdown("""
**Duplicate Examples:**
- "How do I learn Python?" 
- "What's the best way to learn Python?"

**Non-Duplicate Examples:**
- "How do I learn Python?"
- "What is Java used for?"
""")
