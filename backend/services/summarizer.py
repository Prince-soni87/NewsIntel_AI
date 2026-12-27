
import spacy
import networkx as nx
import numpy as np

from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nlp = spacy.load("en_core_web_sm")


def validate_input(text, num_sentences):

    if not isinstance(text, str):
        raise TypeError("Article text must be a string.")

    if not isinstance(num_sentences, int) or isinstance(num_sentences, bool):
        raise TypeError("num_sentences must be an integer.")

    if num_sentences < 0:
        raise ValueError("num_sentences cannot be negative.")

    if num_sentences == 0 or not text.strip():
        return False

    return True


def generate_frequency_summary(text, num_sentences=3):

    if not validate_input(text, num_sentences):
        return ""

    doc = nlp(text)
    word_frequencies = []

    for token in doc:
        if not token.is_stop and not token.is_punct and not token.is_space:
            word_frequencies.append(token.lemma_.lower())

    word_freq = Counter(word_frequencies)

    if not word_freq:
        return ""

    max_frequency = max(word_freq.values())

    word_scores = {
        word: frequency / max_frequency
        for word, frequency in word_freq.items()
    }

    sentence_scores = {}

    for sentence in doc.sents:
        words = [
            token.lemma_.lower()
            for token in sentence
            if not token.is_stop
            and not token.is_punct
            and not token.is_space
        ]

        if words:
            score = sum(
                word_scores.get(word, 0) for word in words
            ) / len(words)

            sentence_scores[sentence.text.strip()] = score

    ranked_sentences = sorted(
        sentence_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    selected_texts = {
        sentence for sentence, score in ranked_sentences[:num_sentences]
    }

    summary = [
        sentence.text.strip()
        for sentence in doc.sents
        if sentence.text.strip() in selected_texts
    ]

    return " ".join(summary)


def generate_textrank_summary(text, num_sentences=3):

    if not validate_input(text, num_sentences):
        return ""

    doc = nlp(text)

    sentences = [
        sentence.text.strip()
        for sentence in doc.sents
        if sentence.text.strip()
    ]

    if not sentences:
        return ""

    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    vectorizer = TfidfVectorizer()
    sentence_vectors = vectorizer.fit_transform(sentences)

    similarity_matrix = cosine_similarity(sentence_vectors)
    np.fill_diagonal(similarity_matrix, 0)

    graph = nx.from_numpy_array(similarity_matrix)
    scores = nx.pagerank(graph, weight="weight")

    ranked_sentences = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    selected_indices = {
        index for index, score in ranked_sentences[:num_sentences]
    }

    summary = [
        sentence
        for index, sentence in enumerate(sentences)
        if index in selected_indices
    ]

    return " ".join(summary)
