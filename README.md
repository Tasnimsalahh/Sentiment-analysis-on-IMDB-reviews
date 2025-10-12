# 🎬 IMDB Sentiment Analysis Web App

A deep learning web application that analyzes movie reviews and predicts sentiment (positive/negative) using a Bidirectional LSTM neural network trained on 50,000 IMDB reviews.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🌟 Features

- **Real-time Sentiment Analysis**: Instantly classify movie reviews as positive or negative
- **Interactive Web Interface**: Clean, user-friendly Streamlit dashboard
- **High Accuracy**: 89% accuracy on test dataset
- **Confidence Scores**: View prediction confidence for each analysis
- **Example Reviews**: Pre-loaded examples to test the model
- **Deep Learning**: Powered by Bidirectional LSTM neural network

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| **Test Accuracy** | 89.20% |
| **Test Loss** | 0.2840 |
| **Precision (Positive)** | 91% |
| **Recall (Positive)** | 87% |
| **Precision (Negative)** | 88% |
| **Recall (Negative)** | 91% |

## 🏗️ Model Architecture

```
Input (Text Review)
    ↓
Embedding Layer (20,000 words, 128 dimensions)
    ↓
Bidirectional LSTM (64 units)
    ↓
Dropout (40%)
    ↓
Dense Layer (64 units, ReLU)
    ↓
Dropout (30%)
    ↓
Output Layer (Sigmoid activation)
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Tasnimsalahh/Sentiment-analysis-on-IMDB-reviews.git
cd Sentiment-analysis-on-IMDB-reviews
```

2. **Create virtual environment** (recommended)
```bash
python -m venv sent_env
# On Windows:
sent_env\Scripts\activate
# On Mac/Linux:
source sent_env/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the application**
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
sentiment-analysis-imdb/
│
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── sentiment_model.h5              # Trained LSTM model
├── tokenizer.pkl                   # Fitted tokenizer
├── Sentiment_Analysis_IMDB.ipynb   # Training notebook (Colab)
└── README.md                       # Project documentation
```

## 🛠️ Tech Stack

- **Framework**: Streamlit
- **Deep Learning**: TensorFlow/Keras
- **Model**: Bidirectional LSTM
- **Data Processing**: NumPy, Pandas, NLTK
- **Dataset**: IMDB Movie Reviews (50,000 samples)

## 💻 Usage

1. Launch the app using `streamlit run app.py`
2. Choose from example reviews or write your own
3. Click "Analyze Sentiment" button
4. View the prediction and confidence score

### Example Input:
```
"This movie was absolutely fantastic! The acting was superb and 
the plot kept me engaged throughout. I would definitely recommend 
it to anyone who loves great cinema."
```

### Output:
- **Sentiment**: Positive 😊
- **Confidence**: 94.56%

## 📈 Training Details

### Dataset
- **Source**: IMDB Movie Reviews
- **Size**: 50,000 reviews (25,000 train, 25,000 test)
- **Classes**: Binary (Positive/Negative)
- **Balance**: 50/50 split

## 📸 Screenshots

### Main Interface
<img width="1919" height="985" alt="image" src="https://github.com/user-attachments/assets/a4c8cd08-0e95-41ed-a69d-946d8a29908a" />

### Positive Review Analysis
<img width="836" height="828" alt="image" src="https://github.com/user-attachments/assets/37145fd2-1631-4b9d-953b-969764b0f142" />

### Negative Review Analysis
<img width="798" height="807" alt="image" src="https://github.com/user-attachments/assets/56141cff-8ab1-4064-8e95-6d4936dfcc0b" />
---

## 👩‍💻 Author

**Tasnim Salah**  
*Aspiring AI Engineer | Python & Data Enthusiast*  
🔗 [LinkedIn](https://www.linkedin.com/in/tasnim-salahh/) • [GitHub](https://github.com/Tasnimsalahh)

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: [IMDB Movie Reviews Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Framework**: [Streamlit](https://streamlit.io/)
- **Deep Learning**: [TensorFlow/Keras](https://www.tensorflow.org/)
