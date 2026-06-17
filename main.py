import json
from keybert import KeyBERT
import requests
from bs4 import BeautifulSoup
import spacy


nlp = spacy.load("en_core_web_sm")
kw_model = KeyBERT()

print("spaCy model loaded!")

url = input("Enter webpage URL: ")

response = requests.get(url)

soup = BeautifulSoup(response.text, "html.parser")

title = soup.title.text.strip()

print("\nPage Title:")
print(title)

print("\nMeta Description:")

meta_tag = soup.find("meta", attrs={"name": "description"})

if meta_tag:
    meta_description = meta_tag["content"]
else:
    meta_description = ""

print(meta_description)


print("\nH1:")

h1_tag = soup.find("h1")

if h1_tag:
    h1_text = h1_tag.get_text(strip=True)
else:
    h1_text = ""

print(h1_text)


print("\nH2 Tags:")

h2s = soup.find_all("h2")[:5]

if h2s:
    for h2 in h2s:
        print("-", h2.get_text(strip=True))
else:
    print("No H2 tags found")

for tag in soup(["script", "style", "nav", "footer"]):
    tag.decompose()


content = soup.find("article")

if content is None:
    content = soup.find("main")

if content is None:
    content = soup.body

body_text = content.get_text(separator=" ", strip=True)
doc = nlp(body_text)

entities = []

allowed_labels = {
    "ORG",
    "PRODUCT",
    "PERSON",
    "GPE",
    "NORP"
}

for ent in doc.ents:
    if ent.label_ in allowed_labels:
        entities.append({
            "text": ent.text,
            "label": ent.label_
        })

print("\nEntities:")

for entity in entities[:10]:
    print(entity)


clean_tokens = []

for token in doc:
    if not token.is_stop and not token.is_punct:
        clean_tokens.append(token.lemma_.lower())

clean_text = " ".join(clean_tokens)

weighted_text = (
    (title + " ") * 6 +
    (h1_text + " ") * 3 +
    (meta_description + " ") * 2 +
    clean_text
)

print("\nWeighted Text Preview:")
print(weighted_text[:500])

keywords = kw_model.extract_keywords(
    clean_text,
    keyphrase_ngram_range=(2, 3),
    stop_words="english",
    top_n=10
)

print("\nKeywords:")

for keyword, score in keywords:
    print(keyword, "->", round(score, 4))

primary_keyword = keywords[0]

secondary_keywords = keywords[1:]

print("\nClean Text:")
print(clean_text[:500])


print("\nBody Text:")
print(body_text[:500])



result = {
    "metadata": {
        "title": title,
        "meta_description": meta_description,
        "h1": h1_text,
        "h2": [h.get_text(strip=True) for h in h2s]
    },

    "primary_keyword": {
        "keyword": primary_keyword[0],
        "score": round(primary_keyword[1], 4)
    },

    "secondary_keywords": [
        {
            "keyword": keyword,
            "score": round(score, 4)
        }
        for keyword, score in secondary_keywords
    ],

    "entities": entities
}

print("\nJSON Output:")
print(json.dumps(result, indent=4))