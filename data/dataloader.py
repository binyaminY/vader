import json
from pathlib import Path

import pandas as pd
from icecream import ic
from sklearn.model_selection import train_test_split


def split_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the reviews into 70% training, 20% test, and 10% validation."""
    train_df, remaining_df = train_test_split(df, train_size=0.7, random_state=42)
    test_df, val_df = train_test_split(remaining_df, train_size=2 / 3, random_state=42)

    return train_df, test_df, val_df

def balance_data(df:pd.DataFrame)->pd.DataFrame:

    # Min count of sentiment category
    min_count = df['sentiment'].value_counts().min()
    # min_count = 10000

    # Create a new DataFrame to store the balanced data
    balanced_df = pd.DataFrame()

    # Iterate through each category
    for category in df['sentiment'].unique():
        # Randomly sample 'min_count' reviews from each category
        sampled_reviews = df[df['sentiment'] == category].sample(min_count, random_state=42)
        
        # Append the sampled reviews to the balanced DataFrame
        balanced_df = pd.concat([balanced_df, sampled_reviews], ignore_index=True)
    
    return balanced_df

def get_sentiment_from_rating(rating:float)->str:
    """Convert rating to sentiments"""

    rating = int(rating)
    if rating < 3:
        return "negative"
    elif rating > 3:
        return "positive"
    else:
        return "neutral"

data_path = Path(__file__).resolve().parent / "fashion_data" / "AMAZON_FASHION.json"
if not data_path.is_file():
    raise FileNotFoundError(f"Amazon Fashion reviews not found at {data_path}. See README.md for setup.")

with data_path.open(encoding="utf-8") as file:
    review_data = pd.DataFrame.from_records(
        ((review.get("overall"), review.get("reviewText")) for review in map(json.loads, file)),
        columns=["overall", "reviewText"],
    )

review_data = review_data.dropna().reset_index(drop=True)
review_data['sentiment'] = review_data['overall'].apply(get_sentiment_from_rating)
ic(len(review_data), "reviews loaded.")

balanced_review_data = balance_data(review_data)
ic(len(balanced_review_data), "reviews available.")

train_data, test_data, val_data = split_dataframe(balanced_review_data)

