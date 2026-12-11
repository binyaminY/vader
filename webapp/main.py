import streamlit as st

from llm.prompt_analyser import SentimentError, predict_sentiment


def main() -> None:
    st.title("Product Review Sentiment Analysis")
    review = st.text_area("Enter your product review here:").strip()
    if st.button("Predict Sentiment"):
        if not review:
            st.error("Please enter a review before predicting sentiment.")
            return

        try:
            sentiment = predict_sentiment(review)
        except SentimentError as exc:
            st.error(str(exc))
        else:
            st.header(f"Sentiment: {sentiment}")


if __name__ == "__main__":
    main()
