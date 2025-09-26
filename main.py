from datasets import load_dataset
import pandas as pd

# Load dataset
dataset = load_dataset(
    "ErfanMoosaviMonazzah/fake-news-detection-dataset-English")

# Convert training split to pandas DataFrame
df = pd.DataFrame(dataset["train"])

# Combine title + text into one column
df["content"] = df["title"] + " " + df["text"]

# Keep only the content and label
df = df[["content", "label"]]

# Show first 5 rows
print(df.head())

# This script loads a fake news detection dataset from Hugging Face.
# Converts the Hugging Face dataset to a pandas DataFrame.
# Creates a new column content = title + text.
# Keeps only content and label (so we’re ready for ML).
# Prints the first 5 rows so you can preview.
# You can run this script with: python main.py
