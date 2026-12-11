import unittest

from vader.analyzer import ReviewSentimentAnalyzer


class JoinedWordsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = ReviewSentimentAnalyzer()

    def test_joined_scores_match_spaced_phrases(self):
        for joined, spaced in [
            ("verygood", "very good"),
            ("reallybad!", "really bad!"),
            ("notgood", "not good"),
            ("nevergood", "never good"),
            ("This is VERYGOOD!", "This is VERY GOOD!"),
            ("verygood 😍", "very good 😍"),
        ]:
            with self.subTest(joined=joined):
                self.assertEqual(
                    self.analyzer.polarity_scores(joined),
                    self.analyzer.polarity_scores(spaced),
                )

    def test_preserves_existing_words_and_unknown_tokens(self):
        for text in ["notable", "good", "very good", "veryunknownword", "", "😊"]:
            with self.subTest(text=text):
                self.assertEqual(self.analyzer.normalize_joined_words(text), text)

    def test_intensity_and_negation_are_preserved(self):
        score = lambda text: self.analyzer.polarity_scores(text)["compound"]
        self.assertGreater(score("verygood"), score("good"))
        self.assertLess(score("notgood"), 0)

    def test_repeated_letters_and_symbols(self):
        for original, expected in [
            ("woww", "wow"), ("gooddd", "good"),
            ("goooood", "good"), ("baaad", "bad"),
            ("amaaaazing", "amazing"), ("terribleee", "terrible"),
            ("WOWWWW!!!", "WOW!!!"), ("good*!", "good!"),
            ("#great", "great"), ("verygooddd", "very good"),
        ]:
            with self.subTest(original=original):
                self.assertEqual(self.analyzer.normalizer.normalize(original), expected)
                self.assertEqual(self.analyzer.polarity_scores(original),
                                 self.analyzer.polarity_scores(expected))

    def test_preserves_valid_words_and_special_content(self):
        for text in ["goods", "food", "mood", "god", "book", "not good!",
                     "https://good.com", "me@good.com", "😊 ❤️", ":)",
                     "unknownword", "", "good\n bad"]:
            with self.subTest(text=text):
                self.assertEqual(self.analyzer.normalizer.normalize(text), text)


if __name__ == "__main__":
    unittest.main()
