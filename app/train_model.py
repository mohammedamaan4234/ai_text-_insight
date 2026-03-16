import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def main():
    # Tiny training set for demo purposes (replace with your own data later)
    texts = [
        "I love this product", "This is amazing", "Great quality and fast delivery",
        "Excellent experience", "Very satisfied",
        "I hate this", "Terrible service", "Worst purchase ever",
        "Not worth it", "Very disappointed"
    ]
    labels = [
        "positive", "positive", "positive", "positive", "positive",
        "negative", "negative", "negative", "negative", "negative"
    ]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    model.fit(texts, labels)

    joblib.dump(model, "model.pkl")
    print("✅ model.pkl created successfully")

if __name__ == "__main__":
    main()
