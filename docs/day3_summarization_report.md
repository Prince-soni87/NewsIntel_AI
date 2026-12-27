# Day 3 — News Summarization

## 1. Objective
Implement extractive news summarization using two approaches:
- Frequency-based sentence scoring
- TextRank graph-based sentence ranking

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Implementation |
| spaCy | Sentence segmentation, tokenization and lemmatization |
| Scikit-learn | TF-IDF vectorization and cosine similarity |
| NetworkX | Sentence graph and PageRank |
| NumPy | Similarity matrix operations |
| pytest | Automated testing |

## 3. Frequency-Based Summarization

Steps:
1. Process the article using spaCy.
2. Remove stopwords, punctuation and spaces.
3. Lemmatize the remaining words.
4. Calculate word frequencies.
5. Normalize word frequencies.
6. Calculate sentence scores using the average word score.
7. Select the highest-scoring sentences.
8. Restore their original article order.

Word score:

Score(word) = Frequency(word) / Maximum word frequency

Sentence score:

Sentence score = Sum of meaningful word scores / Number of meaningful words

## 4. TextRank Summarization

Steps:
1. Split the article into sentences using spaCy.
2. Convert each sentence into a TF-IDF vector.
3. Calculate pairwise cosine similarity.
4. Set diagonal similarity values to zero to remove self-connections.
5. Create a weighted sentence graph using NetworkX.
6. Apply PageRank to calculate sentence importance.
7. Select the highest-ranked sentences.
8. Restore their original article order.

## 5. Input Validation

Both summarizers validate:
- Article must be a string.
- Sentence count must be an integer.
- Boolean values are rejected as sentence counts.
- Negative sentence counts raise ValueError.
- Empty articles and zero requested sentences return an empty string.

## 6. Automated Testing

Testing framework: pytest

Total test cases: 24

Test coverage:
- Normal article
- Empty article
- One-sentence article
- More requested sentences than available
- Zero requested sentences
- Negative sentence count
- Invalid article input types
- Invalid sentence count types

Result: 24 passed.

## 7. Limitations

- Both methods are extractive; they select original sentences rather than generating new text.
- Frequency-based scoring relies on word frequency and does not deeply understand meaning.
- TextRank relies on lexical similarity between sentences.
- TF-IDF may not capture semantic similarity when different words express similar meanings.
- Neither approach guarantees that the selected sentences form a perfectly coherent summary.

## 8. Future Improvements

- Experiment with Sentence-BERT embeddings.
- Add abstractive summarization using models such as BART or T5.
- Compare summary quality using ROUGE.
- Add configurable summary length.
- Integrate summarization into the NewsIntel AI application.

## 9. Conclusion

Day 3 implemented two extractive summarization algorithms and validated them with 24 automated tests. The summarization service is ready for integration into the application, subject to further quality evaluation.
