
# Day 2 — News Classification

## 1. Objective
Build a machine learning system that classifies news articles
into eight categories.

## 2. Dataset
- Dataset: valurank/News_Articles_Categorization
- Cleaned articles: 3,715
- Training samples: 2,600
- Validation samples: 557
- Test samples: 558
- Categories: Business, Entertainment, Health, Politics,
  Science, Sports, Tech, World

## 3. Baseline — TF-IDF + Logistic Regression

### Technology
- TF-IDF for converting text into numerical features.
- Unigrams and bigrams.
- Maximum features: 30,000.
- Logistic Regression with C=10.

### Results
- Validation accuracy: 90.84%
- Validation Macro F1: 90.72%
- Test accuracy: approximately 94%
- Test Macro F1: approximately 94%

## 4. Advanced Model — BERT

### Technology
- Pretrained model: google-bert/bert-base-uncased
- Framework: PyTorch
- Library: Hugging Face Transformers
- Task: 8-class sequence classification
- Maximum sequence length: 256 tokens
- Batch size: 8
- Optimizer: AdamW
- Learning rate: 2e-5
- Weight decay: 0.01
- Epochs: 3
- Hardware: Google Colab Tesla T4 GPU

### Training approach
Used transfer learning by fine-tuning a pretrained BERT
model for the eight news categories.

The tokenizer converts articles into input IDs and attention
masks. BERT generates contextual representations, and a
classification head predicts the news category.

### Validation results
Initial three-epoch experiment:
- Epoch 1 Macro F1: 0.9241
- Epoch 2 Macro F1: 0.9488
- Epoch 3 Macro F1: 0.9510
- Best validation accuracy: 94.97%

A subsequent checkpoint-selection run reported a best
validation Macro F1 of approximately 0.9510.

### Test results
- Test accuracy: approximately 97%
- Test Macro F1: approximately 0.97

### Category-wise F1
| Category | F1 Score |
|---|---:|
| Business | 0.98 |
| Entertainment | 1.00 |
| Health | 0.96 |
| Politics | 0.99 |
| Science | 0.95 |
| Sports | 0.99 |
| Tech | 0.96 |
| World | 0.96 |

## 5. Model Comparison

BERT achieved stronger validation and test performance
than the TF-IDF baseline in this experiment.

BERT is selected as the primary classifier.
TF-IDF + Logistic Regression is retained as a lightweight
baseline and potential fallback.

## 6. Limitations
- BERT uses only the first 256 tokens of each article.
- Longer articles may contain useful information beyond
  the truncation limit.
- BERT requires more memory and computation than TF-IDF.
- Results are based on one dataset and should be tested
  on external news sources before production use.
- Dataset licensing terms should be checked before
  redistribution or commercial use.

## 7. Future Improvements
- Experiment with longer token sequences.
- Explore article chunking.
- Measure inference latency and memory usage.
- Evaluate on external news articles.
- Add explainability and confidence analysis.
