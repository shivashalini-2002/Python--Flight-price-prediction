import pickle
import pandas as pd
from flask import Flask

app = Flask(__name__)

# Corrected DataFrame
df = pd.DataFrame(
    [['Air_India',	'AI-424',	'Kolkata',	'Afternoon',	'one',	'Morning',	'Chennai',	'Economy',	19.42,	6]],
    columns=['airline','flight','source_city','departure_time','stops','arrival_time','destination_city','class','duration','days_left']
)

# Load pipeline
with open(r"D:\data science ppt\classification_project\flight.pkl", "rb") as file:
    pipeline = pickle.load(file)

# Prediction
print(pipeline.predict(df))

