import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Load dataset
df = pd.read_csv("placement_data.csv")

# Features and target
X = df[[
    "CGPA",
    "Internships",
    "AptitudeScore",
    "CommunicationSkills",
    "Projects"
]]

y = df["Placement"]

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "logistic_model.pkl")

print("Model saved as logistic_model.pkl")