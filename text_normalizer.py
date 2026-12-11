#קובץ תיקון המילים לפני העבודה של vader
import re
from itertools import groupby


# מילים נפוצות בביקורות. אפשר להוסיף מילים לרשימה ללא שינוי הלוגיקה.
# שומרים גם מילים ניטרליות כדי לא לתקן בטעות מילה תקינה, למשל goods.
COMMON_WORDS = set("""
wow good great excellent amazing awesome fantastic wonderful perfect nice
love loved lovely like liked happy pleased satisfied beautiful best better
brilliant superb outstanding impressive incredible fabulous helpful useful
comfortable soft smooth easy fast quick reliable durable quality recommend
recommended affordable cheap value worth enjoyable pleasant favorite favourite
bad terrible awful horrible poor worst worse disappointing disappointed
disappoint disappointment hate hated ugly useless broken defective faulty
uncomfortable hard difficult slow expensive overpriced waste wasted boring
annoying annoyed frustrating frustrated unhappy unsatisfied dissatisfied
unreliable damaged flimsy weak rude dirty disgusting regret regretted
okay ok fine average decent mediocre meh sad angry sorry cool fun sweet
very really extremely absolutely totally so too quite pretty super highly
not never no product products item items order ordered delivery shipping
package packaging price money refund return returned service customer seller
size fit fits small large big little color colour design material fabric
shirt dress shoes phone battery screen sound works working buy bought purchase
the this that is was it and but with for my a an of in on to as at
well will still all full feel feeling look looks book food mood goods
""".split())


def _signature(word):
    # חתימה בלי חזרות: גם good וגם gooood מקבלות את החתימה god.
    return "".join(letter for letter, _ in groupby(word))


class ReviewTextNormalizer:
    def __init__(self, lexicon, modifiers):
        # מילים שהמערכת כבר מכירה נשארות ללא שינוי.
        self.known_words = set(lexicon) | COMMON_WORDS | set(modifiers)
        self.prefixes = sorted(
            {word for word in modifiers if word.isalpha()} | {"not", "never"},
            key=lambda word: (-len(word), word),
        )
        self.lexicon = lexicon
        self.candidates = {}
        for word in COMMON_WORDS:
            # מותר להוסיף חזרות לכל אות, אבל אסור למחוק אות מקורית.
            # לכן goodd יכול להפוך ל-good, ואילו god לא יהפוך ל-good.
            pattern = "".join(
                re.escape(letter) + "{" + str(len(list(run))) + ",}"
                for letter, run in groupby(word)
            )
            self.candidates.setdefault(_signature(word), []).append(
                (word, re.compile(pattern))
            )

    def normalize_word(self, word):
        lowered = word.lower()
        if lowered in self.known_words:
            return word
        matches = [
            candidate for candidate, pattern in
            self.candidates.get(_signature(lowered), [])
            if pattern.fullmatch(lowered)
        ]
        # במקרה של יותר מאפשרות אחת לא מנחשים את כוונת הכותב.
        if len(matches) != 1:
            return word
        corrected = matches[0]
        if word.isupper():
            return corrected.upper()
        if word.istitle():
            return corrected.capitalize()
        if word.islower():
            return corrected
        return word

    def normalize_joined_words(self, text):
        def split_word(match):
            word = match.group()
            lowered = word.lower()
            if lowered in self.known_words:
                return word
            for prefix in self.prefixes:
                if lowered.startswith(prefix):
                    suffix = self.normalize_word(word[len(prefix):])
                    if self.lexicon.get(suffix.lower(), 0) != 0:
                        return word[:len(prefix)] + " " + suffix
            return word

        return re.sub(r"\b[A-Za-z]+\b", split_word, text)

    def normalize(self, text):
        # מסירים רק סימני עטיפה נבחרים ליד מילים, למשל good* או #great.
        # משאירים ! ו-? כי הם משפיעים על עוצמת הרגש; גם אימוג'ים נשמרים.
        # לא משנים סימנים בתוך מילה, כתובת דואר או קישור.
        def normalize_token(match):
            token = match.group()
            wrapped = re.fullmatch(r"[*#~]*([A-Za-z]+)[*#~]*([!?.,;:]*)", token)
            if not wrapped:
                return token
            word, punctuation = wrapped.groups()
            word = self.normalize_word(word)
            return self.normalize_joined_words(word) + punctuation

        return re.sub(r"\S+", normalize_token, text)
