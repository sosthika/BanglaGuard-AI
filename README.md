## Model Evaluation

The baseline model uses TF-IDF for text vectorization and Logistic Regression for binary classification.

**Dataset summary:**
- Total records: 3,454
- Fake records: 1,461
- Real records: 1,993
- Training records: 2,590
- Testing records: 864
- Split: 75% training / 25% testing

**Held-out test results:**

| Metric | Score |
|---|---:|
| Accuracy | 96.18% |
| Macro Precision | 96.59% |
| Macro Recall | 95.66% |
| Macro F1-score | 96.05% |

**Confusion Matrix:**

| Actual / Predicted | Fake | Real |
|---|---:|---:|
| Fake | 337 | 28 |
| Real | 5 | 494 |

**Important limitation:** These are preliminary random-split evaluation results. Dataset source and text-length biases may inflate performance. They do not represent verified real-world fact-checking accuracy.

External testing also showed that a real-news example could receive a Fake-like prediction. This demonstrates the need for independent verification and further evaluation.

See [MODEL_EVALUATION_REPORT.md](MODEL_EVALUATION_REPORT.md) for detailed results and limitations.

## Final Project Report

The complete academic project report is available below:

[Download BanglaGuard AI Final Project Report](docs/BanglaGuard_AI_Final_Project_Report.docx)
## 🚀 Live Demo — BanglaGuard AI

🌐 **Frontend Website (Open Live App):**

👉 [Click Here to Open BanglaGuard AI Website](https://banglaguard-frontend.onrender.com)

⚙️ **Backend API:**

👉 [Open Backend API](https://banglaguard-backend.onrender.com)

💚 **Backend Health Status:**

👉 [Check Backend Status](https://banglaguard-backend.onrender.com/health)
