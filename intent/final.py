import os
import joblib
import torch

from dotenv import load_dotenv
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
)
from openai import OpenAI

# -----------------------------------
# Load Environment Variables
# -----------------------------------

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if OPENROUTER_API_KEY is None:
    raise ValueError("OPENROUTER_API_KEY not found.")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY
)

OPENROUTER_MODEL = "google/gemma-4-26b-a4b-it:free"

# -----------------------------------
# Load Saved Model
# -----------------------------------

MODEL_PATH = "intent_model"

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)

model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)

label_encoder = joblib.load("label_encoder.pkl")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)
model.eval()

# -----------------------------------
# Rewrite Query
# -----------------------------------

def rewrite_query(query):

    try:

        response = client.chat.completions.create(
            model=OPENROUTER_MODEL,
            messages=[
                {
                    "role": "system",
                    "content":
                    "Rewrite the shopping query. Return only the corrected query."
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            temperature=0,
            max_tokens=40
        )

        return response.choices[0].message.content.strip()

    except Exception as e:

        print(e)

        return query


# -----------------------------------
# Predict Intent
# -----------------------------------

def predict_intent(query):

    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():

        outputs = model(**inputs)

    prediction = torch.argmax(outputs.logits, dim=1).item()

    intent = label_encoder.inverse_transform([prediction])[0]

    return intent


# -----------------------------------
# Complete Pipeline
# -----------------------------------

def run_pipeline(query):

    rewritten_query = rewrite_query(query)

    intent = predict_intent(rewritten_query)

    return {
        "Raw Query": query,
        "Rewritten Query": rewritten_query,
        "Predicted Intent": intent
    }


# -----------------------------------
# Main
# -----------------------------------

if __name__ == "__main__":

    while True:

        query = input("\nEnter Query (exit to quit): ")

        if query.lower() == "exit":
            break

        result = run_pipeline(query)

        print("\n---------------------------")
        print("Raw Query        :", result["Raw Query"])
        print("Rewritten Query  :", result["Rewritten Query"])
        print("Predicted Intent :", result["Predicted Intent"])
        print("---------------------------")