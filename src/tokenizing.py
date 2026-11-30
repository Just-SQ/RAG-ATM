import re
# from nltk.stem import PorterStemmer

class Tokenizer:
    def __init__(self) -> None:
        self.stopwords: set[str] = self.load_stopwords()

    def load_stopwords(self) -> set[str]:
        with open("src/stopwords.txt") as f:
            stopwords: set[str] = set(f.read().splitlines())
        return stopwords

    def tokenize(self, text: str) -> list[str]:
        words: list[str] = text.lower().split()
        tokens: list[str] = []
        # stemmer = PorterStemmer()
        for word in words:
            splited_word: list[str] = re.findall("[a-z0-9]+", word)
            for w in splited_word:
                if w not in self.stopwords:
                    tokens.append(w)
        return tokens
