import pandas as pd
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# get stopwords
stop_words = set(stopwords.words('english'))

# function to remove stopwords
def remove_stopwords(text):
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)

# full preprocessing function
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = remove_stopwords(text)
    return text

# function to train model
def train_model():
    # load dataset
    df = pd.read_csv("sms.tsv", sep='\t', names=["label", "messages"])

    # convert labels to numbers
    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    # clean messages
    df["clean_msg"] = df["messages"].apply(preprocess)

    # convert text to numbers
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["clean_msg"])
    y = df["label"]

    # train model
    model = MultinomialNB()
    model.fit(X, y)

    return model, vectorizer