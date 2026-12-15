
import re
from nltk.stem import PorterStemmer


class Tokenizer:
    """Turn raw text into the normalized terms used by BM25.

    Attributes:
        stopwords: Common words that are dropped.
        stemmer: Porter stemmer reducing words to their root.
    """

    def __init__(self) -> None:
        """Load the stopword list and create the stemmer."""
        self.stopwords: set[str] = self.load_stopwords()
        self.stemmer = PorterStemmer()

    def load_stopwords(self) -> set[str]:
        """Read the stopword list, one word per line.

        Returns:
            The set of stopwords.
        """
        with open("stopwords.txt") as f:
            stopwords: set[str] = set(f.read().splitlines())
        return stopwords

    def tokenize(self, text: str) -> list[str]:
        """Split text into lowercase, stemmed terms without stopwords.

        Args:
            text: Text to tokenize.

        Returns:
            The terms, in the order they appear in the text.
        """
        words: list[str] = text.lower().split()
        tokens: list[str] = []
        for word in words:
            splited_word: list[str] = re.findall("[a-z0-9]+", word)
            for w in splited_word:
                if w not in self.stopwords:
                    tokens.append(self.stemmer.stem(w))
        return tokens
