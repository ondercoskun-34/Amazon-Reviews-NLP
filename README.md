# ⭐ Amazon Electronics Reviews — NLP Rating Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-orange)
![NLP](https://img.shields.io/badge/NLP-Natural%20Language%20Processing-green)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

## 📌 Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning techniques to analyze Amazon electronics customer reviews and predict product ratings from 1 to 5 stars.

An interactive Streamlit application allows users to enter English customer reviews, predict ratings, identify sentiment, and visualize class probabilities.

## 📊 Dataset

- Original dataset: 1,689,188 customer reviews
- Selected dataset: 400,000 reviews
- Training dataset: 320,000 reviews
- Test dataset: 80,000 reviews
- Number of classes: 5
- Reviews per class: 80,000
- Language: English

Dataset source: [Stanford Amazon Product Review Data](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Electronics_5.json.gz)

## 🔍 Project Workflow

1. Data Collection
2. Exploratory Data Analysis (EDA)
3. Data Balancing
4. Text Preprocessing
5. Stopword Removal
6. Lemmatization
7. Sentiment Analysis
8. WordCloud Visualization
9. TF-IDF Feature Extraction
10. Machine Learning Model Training
11. Model Evaluation
12. New Review Prediction
13. Named Entity Recognition (NER)
14. Streamlit Application

## 🤖 Machine Learning Models

| Model | Accuracy | Macro F1 Score |
|---|---:|---:|
| **Logistic Regression** | **55.58%** | **55.26%** |
| Linear SVC | 53.74% | 52.99% |
| XGBoost | 51.76% | 51.17% |
| Multinomial Naive Bayes | 51.23% | 50.52% |
| SGD Classifier | 50.61% | 46.22% |

Logistic Regression achieved the best performance among the evaluated models and was selected for the Streamlit application.

## 🧠 NLP Techniques

- Lowercase conversion
- HTML and URL removal
- Punctuation removal
- Stopword removal with negation preservation
- WordNet Lemmatization
- Unigram and Bigram extraction
- TF-IDF Vectorization
- WordCloud Visualization
- Named Entity Recognition with spaCy

## 💻 Streamlit Application

### Application Preview

![Amazon AI Review Intelligence](prediction.png)

The interactive application provides:

- Customer review input
- Rating prediction from 1 to 5 stars
- Positive, negative, or neutral sentiment
- Prediction probabilities for each rating
- Model performance metrics
- Preprocessed review visualization

### Example Prediction

**Input:**

"Terrible product. Poor quality, stopped working after two days. A complete waste of money. I would not recommend it."

**Output:**

- Predicted Rating: 1/5
- Sentiment: Negative
- Prediction Probability: 99.49%

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- NLTK
- spaCy
- WordCloud
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Google Colab
- NVIDIA Tesla T4 GPU
- Visual Studio Code

## 📁 Project Structure

```text
Amazon-Reviews-NLP/
├── AmazonReviewsNLP.ipynb
├── app.py
├── model.pkl
├── tfidf.pkl
├── requirements.txt
└── README.md
```

## 🚀 Installation and Usage

Install the required application libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## 📈 Results and Limitations

The model performs better when predicting extremely positive and negative reviews, particularly 1-star and 5-star ratings.

Intermediate ratings are more difficult to distinguish because customer reviews may contain similar expressions.

The models were compared and selected using the same balanced test dataset. Therefore, the reported performance does not directly represent the original Amazon rating distribution or an independent final evaluation.

Prediction probabilities should not be interpreted as guaranteed accuracy.

## 🔮 Future Improvements

- Hyperparameter optimization
- Independent validation and test datasets
- Evaluation on the original rating distribution
- Transformer-based models such as BERT
- Deep Learning approaches
- Improved text preprocessing
- Multilingual sentiment analysis

## 👨‍💻 Author

**Önder Coşkun**

Biologist | Data Analysis | Machine Learning | Artificial Intelligence

---

This project was developed for educational purposes and as part of a Data Science and Artificial Intelligence portfolio.