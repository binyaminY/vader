# מטרת הקובץ: בדיקת ביקורות באמצעות VADER
from vader.analyzer import ReviewSentimentAnalyzer



# Initialize VADER
sia = ReviewSentimentAnalyzer()


# ביקורות רגילות ומקרי קצה
reviews = [
    "The headphones sound great and are comfortable to wear.",
    "The zipper broke on the first day. Very disappointing.",
    "The shirt arrived on Tuesday and has two pockets.",
    "The battery life is not good.",
    "The quality is not bad at all.",
    "I love the fit, but the fabric feels cheap.",
    "Great, it broke five minutes after I opened the box.",
    "I LOVE IT!!!",
    "😍❤️😊",
    "The fit is great 🫠",
    "Iloveit",
    "???",
    "",
    "   ",
]

# Analyze each review
for i, review in enumerate(reviews, start=1):

    scores = sia.polarity_scores(review)
    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "POSITIVE"
    elif compound <= -0.05:
        sentiment = "NEGATIVE"
    else:
        sentiment = "NEUTRAL"

    print(f"\nReview {i}: {review!r}")
    print(f"Sentiment: {sentiment}")
    print(f"Compound score: {compound}")
    print("-" * 50)
