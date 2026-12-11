#מטרת הקובץ הזה היא כדי להוסיף ערכים למילון
from pathlib import Path

from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.sentiment.vader import VaderConstants
from text_normalizer import ReviewTextNormalizer


CUSTOM_WORDS = {
    "meh": -1.5,
}

EMOJI_ENTRIES = {
    "😍": ("emojiloveeyes", 3.0),
    "❤️": ("emojiheart", 3.0),
    "😊": ("emojismile", 2.5),
    "🫠": ("emojimelting", -2.0),
}


def replace_emojis(text):
    for emoji, (token, _) in EMOJI_ENTRIES.items():
        text = text.replace(emoji, f" {token} ")
    return text


class ReviewSentimentAnalyzer(SentimentIntensityAnalyzer):
    def __init__(self):
        # The project includes the lexicon, so running needs no NLTK download.
        lexicon = Path(__file__).resolve().parent.parent / "vader_lexicon.txt"
        self.lexicon_file = lexicon.read_text(encoding="utf-8")
        self.lexicon = self.make_lex_dict()
        self.constants = VaderConstants()
        self.lexicon.update(CUSTOM_WORDS)
        self.lexicon.update(EMOJI_ENTRIES.values())
        self.normalizer = ReviewTextNormalizer(
            self.lexicon, self.constants.BOOSTER_DICT
        )

    def make_lex_dict(self):
        # The bundled file includes explanatory comments and blank lines.
        self.lexicon_file = "\n".join(
            line for line in self.lexicon_file.splitlines()
            if line.strip() and not (line.startswith("#") and "\t" not in line)
        )
        return super().make_lex_dict()

    def normalize_joined_words(self, text):
        return self.normalizer.normalize_joined_words(text)

    def polarity_scores(self, text):
        # קודם מתקנים את הטקסט, ורק אחר כך VADER מחשב את הרגש.
        text = self.normalizer.normalize(text)
        return super().polarity_scores(replace_emojis(text))
