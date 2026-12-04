# Aerial Object Classification — Model Comparison Report

## Test Set Evaluation Summary (215 Unseen Images: 121 Bird, 94 Drone)

| Model                    |   Test Accuracy |   Precision |   Recall |   F1-Score |   Train Time (s) |   Model Size (MB) |
|:-------------------------|----------------:|------------:|---------:|-----------:|-----------------:|------------------:|
| Custom CNN               |          0.8884 |       0.907 |   0.8298 |     0.8667 |            429.3 |              4.92 |
| MobileNetV2 (Fine-Tuned) |          0.9674 |       0.978 |   0.9468 |     0.9622 |            340.3 |             20.86 |

## Key Takeaway
Fine-tuned MobileNetV2 outperforms the Custom CNN across accuracy, precision, recall, and F1-score while converging faster, making it the selected production model for Streamlit deployment.
