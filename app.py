import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ===== same as your notebook =====
data = pd.read_csv('spam.csv')
data = data[['Category','Message']]

data['Category'] = data['Category'].replace(['ham','spam'],['NotSpam','Spam'])

mess = data['Message']
cat = data['Category']

cv = CountVectorizer(stop_words='english')
features = cv.fit_transform(mess)

model = MultinomialNB()
model.fit(features, cat)

# ===== YOUR FUNCTION (copy from notebook) =====
def predict(message):
    input_message = cv.transform([message])
    result = model.predict(input_message)
    return result[0]

# ===== UI (same as yours) =====
st.header('Spam mail detection')

input_mess = st.text_input('Enter Message Here')

if st.button('Validate'):
    output = predict(input_mess)
    st.write(output)