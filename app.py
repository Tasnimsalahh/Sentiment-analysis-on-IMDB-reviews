import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import re

# Page configuration
st.set_page_config(
    page_title="IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .stTextArea textarea {
        font-size: 1.1rem;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_tokenizer():
    """Load the trained model and tokenizer"""
    try:
        model = tf.keras.models.load_model('sentiment_model.h5')
        with open('tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        return model, tokenizer
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def clean_text(text):
    """Clean the input text"""
    text = re.sub(r'<.*?>', '', text)  # Remove HTML tags
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove non-alphanumeric
    text = text.lower()
    return text

def predict_sentiment(text, model, tokenizer, max_len=500):
    """Predict sentiment of the input text"""
    # Clean and preprocess
    cleaned_text = clean_text(text)
    
    # Tokenize and pad
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(sequence, maxlen=max_len)
    
    # Predict
    prediction = model.predict(padded, verbose=0)
    
    # Extract the probability value
    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]
    if hasattr(prediction, 'shape') and len(prediction.shape) > 1:
        prediction = prediction[0][0]
    elif hasattr(prediction, '__len__'):
        prediction = prediction[0]
    
    # Convert to float
    prediction = float(prediction)
    
    return prediction

# Main app
def main():
    # Header
    st.markdown('<p class="main-header">🎬 IMDB Movie Review Sentiment Analyzer</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Description
    st.markdown("""
    This app uses a **Bidirectional LSTM** neural network trained on 50,000 IMDB movie reviews 
    to predict whether a review is **positive** or **negative**.
    
    **Model Architecture:**
    - Embedding Layer (128 dimensions)
    - Bidirectional LSTM (64 units)
    - Dropout layers for regularization
    - Dense layers with sigmoid activation
    
    **Accuracy:** ~89% on test data
    """)
    
    st.markdown("---")
    
    # Load model
    with st.spinner("Loading model..."):
        model, tokenizer = load_model_and_tokenizer()
    
    if model is None or tokenizer is None:
        st.error("Failed to load model. Please ensure 'sentiment_model.h5' and 'tokenizer.pkl' are in the directory.")
        return
    
    # Input section
    st.subheader("📝 Enter a Movie Review")
    
    # Example reviews
    examples = {
        "Positive Example": "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged throughout. I would definitely recommend it to anyone who loves great cinema.",
        "Negative Example": "What a waste of time. The plot was predictable, the acting was terrible, and I couldn't wait for it to end. Definitely not worth watching.",
        "Custom": ""
    }
    
    example_choice = st.selectbox("Choose an example or write your own:", list(examples.keys()))
    
    if example_choice == "Custom":
        review_text = st.text_area(
            "Write your review here:",
            height=150,
            placeholder="E.g., This movie was amazing! The storyline was captivating..."
        )
    else:
        review_text = st.text_area(
            "Review text:",
            value=examples[example_choice],
            height=150
        )
    
    # Predict button
    if st.button("🔍 Analyze Sentiment", type="primary"):
        if not review_text.strip():
            st.warning("Please enter a review first!")
        else:
            with st.spinner("Analyzing..."):
                # Make prediction
                prediction = predict_sentiment(review_text, model, tokenizer)
                
                # Display results
                st.markdown("---")
                st.subheader("📊 Results")
                
                # Create columns for better layout
                col1, col2 = st.columns(2)
                
                with col1:
                    sentiment = "Positive 😊" if prediction > 0.5 else "Negative 😞"
                    sentiment_color = "green" if prediction > 0.5 else "red"
                    st.markdown(f"**Sentiment:** <span style='color:{sentiment_color}; font-size:1.5rem;'>{sentiment}</span>", 
                               unsafe_allow_html=True)
                
                with col2:
                    confidence = prediction if prediction > 0.5 else 1 - prediction
                    st.metric("Confidence", f"{confidence*100:.2f}%")
                
                # Confidence bar
                st.progress(float(prediction))
                st.caption(f"Raw score: {prediction:.4f} (0 = Negative, 1 = Positive)")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray; font-size: 0.9rem;'>
    Built with TensorFlow/Keras and Streamlit | Model trained on IMDB Dataset
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()