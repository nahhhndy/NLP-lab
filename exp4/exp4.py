import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

# Input documents
docs = []

n = int(input("Enter number of documents: "))

for i in range(n):
    docs.append(input(f"Enter document {i + 1}: "))

# Input query
query = input("\nEnter search query: ")

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(docs)
query_vec = vectorizer.transform([query])

scores = cosine_similarity(query_vec, X)

print("\nTF-IDF Similarity Scores:")
for i, s in enumerate(scores[0]):
    print(f"Document {i + 1}: {s:.3f}")

n_components = min(2, X.shape[1] - 1)

svd = TruncatedSVD(n_components=n_components, random_state=42)

X_lsa = svd.fit_transform(X)
query_lsa = svd.transform(query_vec)

lsa_scores = cosine_similarity(query_lsa, X_lsa)

print("\nLSA Similarity Scores:")
for i, s in enumerate(lsa_scores[0]):
    print(f"Document {i + 1}: {s:.3f}")

# Most relevant document
best = np.argmax(lsa_scores[0])

print("\nMost Relevant Document:")
print(docs[best])