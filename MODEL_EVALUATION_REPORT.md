# BanglaGuard AI — Model Evaluation Report

## 1. Project Overview

BanglaGuard AI is an experimental Bangla fake-news classification application. It analyzes Bangla headlines, claims and news excerpts using machine learning. It also supports screenshot text extraction through Optical Character Recognition (OCR).

## 2. Model Information

- Model: TF-IDF + Logistic Regression
- Classification task: Binary classification
- Classes: Fake and Real
- Backend: FastAPI
- Frontend: React and Vite
- OCR: EasyOCR
- Prediction storage: SQLite (verify database implementation)

## 3. Dataset Summary

The prepared dataset contains 3,454 records.

| Class | Records |
|---|---:|
| Fake | 1,461 |
| Real | 1,993 |
| Total | 3,454 |

The dataset was divided into training and testing subsets using a 75:25 split.

| Subset | Records |
|---|---:|
| Training | 2,590 |
| Testing | 864 |

## 4. Model Performance

The model achieved the following results on the held-out test set:

| Metric | Score |
|---|---:|
| Accuracy | 96.18% |
| Macro Precision | 96.59% |
| Macro Recall | 95.66% |
| Macro F1-score | 96.05% |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Fake | 98.54% | 92.33% | 95.33% |
| Real | 94.64% | 99.00% | 96.77% |

### Confusion Matrix

| Actual / Predicted | Fake | Real |
|---|---:|---:|
| Fake | 337 | 28 |
| Real | 5 | 494 |

## 5. Functional Testing

The following application features were tested:

- Backend health endpoint.
- Frontend-to-backend connection.
- Bangla text prediction.
- Prediction history display.
- Screenshot upload.
- Bangla OCR extraction.
- OCR-based text prediction.

## 6. External Testing and Error Analysis

An external 2026 news example concerning the India–Bangladesh Ganges water-sharing treaty received a Fake-like prediction with 60% model confidence.

The expected category was Real, subject to independent verification of the original report. This result demonstrates a possible false positive on unseen news.

A fictional OCR test image was also processed successfully. Its extracted Bangla text received a Real-like prediction with 70% confidence. This was a functional OCR test, not a verified classification success.

## 7. Limitations

1. The dataset may contain source and text-length biases.
2. Random-split evaluation may overestimate real-world performance.
3. TF-IDF and Logistic Regression have limited ability to understand context and meaning.
4. Political, satirical and mixed Bangla-English content may be difficult to classify.
5. OCR can introduce spelling and character recognition errors.
6. Model confidence is not proof that a news claim is true or false.
7. Independent real-world evaluation is still required.

## 8. Future Improvements

- Collect a larger and more diverse verified Bangla news dataset.
- Evaluate using source-based or time-based data splits.
- Explore BanglaBERT and multilingual transformer models.
- Improve OCR text cleaning and normalization.
- Add explainability and verified-source references.
- Conduct more independent external testing.

## 9. Conclusion

BanglaGuard AI demonstrates an end-to-end Bangla news classification workflow with a machine-learning model, web interface, backend API, prediction history and screenshot-based OCR.

The baseline model achieved 96.18% accuracy on its held-out test set. However, dataset bias and external testing limitations mean this result should not be interpreted as real-world fact-checking accuracy.

The application is intended as an experimental decision-support tool, not a replacement for professional fact-checking or independent verification.