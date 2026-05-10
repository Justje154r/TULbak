import matplotlib.pyplot as plt
import numpy as np

# === Твои реальные результаты из переписки ===

models = ["LogReg", "XGBoost"]

accuracy = [0.80, 0.55]

f1_class0 = [0.89, 0.65]
f1_class1 = [0.00, 0.37]

precision_class0 = [0.80, 0.85]
precision_class1 = [0.00, 0.26]

recall_class0 = [1.00, 0.53]
recall_class1 = [0.00, 0.64]

# === График Accuracy ===
plt.figure(figsize=(7, 5))
plt.bar(models, accuracy)
plt.title("Accuracy comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.grid(axis="y")
plt.show()

# === График F1 (по классам) ===
x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, f1_class0, width, label='F1 (class 0)')
plt.bar(x + width/2, f1_class1, width, label='F1 (class 1)')
plt.xticks(x, models)
plt.ylim(0, 1)
plt.title("F1-score comparison")
plt.legend()
plt.grid(axis="y")
plt.show()

# === График Precision/Recall (по классам) ===
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.bar(x - width/2, precision_class0, width, label='class 0')
plt.bar(x + width/2, precision_class1, width, label='class 1')
plt.xticks(x, models)
plt.ylim(0, 1)
plt.title("Precision comparison")
plt.legend()
plt.grid(axis="y")

plt.subplot(1, 2, 2)
plt.bar(x - width/2, recall_class0, width, label='class 0')
plt.bar(x + width/2, recall_class1, width, label='class 1')
plt.xticks(x, models)
plt.ylim(0, 1)
plt.title("Recall comparison")
plt.legend()
plt.grid(axis="y")

plt.tight_layout()
plt.show()
