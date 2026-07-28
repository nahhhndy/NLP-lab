import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download resources
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Input paragraph
text = input("Enter multiple sentences:\n")

# Split into sentences
sentences = sent_tokenize(text)

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

print("\nNumber of Sentences:", len(sentences))

for i, sentence in enumerate(sentences, start=1):
    print(f"\n----- Sentence {i} -----")

    tokens = word_tokenize(sentence)

    stemmed_words = [stemmer.stem(word) for word in tokens]

    lemmatized_words = [lemmatizer.lemmatize(word) for word in tokens]

    print("Original Sentence:")
    print(sentence)

    print("\nTokens:")
    print(tokens)

    print("\nStemmed Words:")
    print(stemmed_words)

    print("\nLemmatized Words:")
    print(lemmatized_words)