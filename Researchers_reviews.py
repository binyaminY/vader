#מטרת הקובץ: לעבור על 60 אלף הביקורות של החוקרים ולעדכן על אחוז ההצלחה בסיווג
import argparse
import csv
from pathlib import Path

from vader.analyzer import ReviewSentimentAnalyzer


TEST_REVIEWS = Path(__file__).resolve().parent / "results" / "vader" / "data.csv"


def classify(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show-reviews", action="store_true",
        help="Print each review, its reference label and both predictions.",
    )
    args = parser.parse_args()
    if not TEST_REVIEWS.is_file():
        parser.error(f"Saved test reviews file is missing: {TEST_REVIEWS}")

    analyzer = ReviewSentimentAnalyzer()
    total = correct_raw = correct_processed = 0

    with TEST_REVIEWS.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        required = {"reviewText", "processedReviewText", "sentiment"}
        if not required.issubset(rows.fieldnames or []):
            parser.error("The test file must include reviewText, processedReviewText and sentiment.")

        for total, row in enumerate(rows, start=1):
            review = row["reviewText"]
            reference = row["sentiment"]
            raw_score = analyzer.polarity_scores(review)["compound"]
            processed_score = analyzer.polarity_scores(row["processedReviewText"])["compound"]
            raw_label = classify(raw_score)
            processed_label = classify(processed_score)
            correct_raw += raw_label == reference
            correct_processed += processed_label == reference

            if args.show_reviews:
                print(f"\nReview {total}: {review!r}")
                print(f"Reference from star rating: {reference}")
                print(f"Original text: {raw_label} ({raw_score:+.4f})")
                print(f"Processed text: {processed_label} ({processed_score:+.4f})")

    if not total:
        parser.error("The test file contains no reviews.")

    print(f"Reviews evaluated: {total:,}")
    print(f"Original text accuracy: {correct_raw / total:.2%} ({correct_raw:,}/{total:,})")
    print(
        f"Processed text accuracy: {correct_processed / total:.2%} "
        f"({correct_processed:,}/{total:,})"
    )


if __name__ == "__main__":
    main()
