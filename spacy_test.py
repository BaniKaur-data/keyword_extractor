import spacy

nlp = spacy.load("en_core_web_sm")

text = "Rolex is a Swiss luxury watch manufacturer."

doc = nlp(text)

print("Model loaded successfully!")

print("\nNamed Entities:")

for ent in doc.ents:
    print(ent.text, "-", ent.label_)