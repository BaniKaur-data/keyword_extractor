from keybert import KeyBERT

kw_model = KeyBERT()

text = """
spaCy is an open source library for Natural Language Processing in Python.
It provides tokenization, lemmatization, named entity recognition and many NLP features.
"""

keywords = kw_model.extract_keywords(
    text,
    keyphrase_ngram_range=(1, 2),
    stop_words="english",
    top_n=5
)

print("\nKeywords:")

for keyword, score in keywords:
    print(keyword, "->", score)