# =========================================
# STEP 1: Import Library
# =========================================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    roc_curve
)
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# =========================================
# STEP 2: Load Data
# =========================================
df = pd.read_csv("processed_kelulusan2.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

sc = StandardScaler()
Xs = sc.fit_transform(X)

X_train, X_temp, y_train, y_temp = train_test_split(
    Xs, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

print(X_train.shape, X_val.shape, X_test.shape)

# =========================================
# STEP 3: Base Model (as provided)
# =========================================
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", "AUC"]
)

model.summary()

es = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=32,
    callbacks=[es], verbose=1
)

# =========================================
# STEP 4: Evaluation
# =========================================
loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
print("Test Accuracy:", acc)
print("Test AUC:", auc)

y_proba = model.predict(X_test).ravel()
y_pred = (y_proba >= 0.5).astype(int)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=3))

# =========================================
# STEP 5: Learning Curve
# =========================================
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Learning Curve")
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=120)
plt.show()

# =========================================
# STEP 6: Eksperimen Model
# =========================================
def build_and_train(neurons=32, optimizer="adam", dropout=0.3, l2_reg=0.0):
    print(f"\n=== Eksperimen: Neuron={neurons}, Optimizer={optimizer}, Dropout={dropout}, L2={l2_reg} ===")

    model_exp = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(neurons, activation="relu",
                     kernel_regularizer=regularizers.l2(l2_reg)),
        layers.BatchNormalization(),
        layers.Dropout(dropout),
        layers.Dense(neurons // 2, activation="relu",
                     kernel_regularizer=regularizers.l2(l2_reg)),
        layers.Dense(1, activation="sigmoid")
    ])

    if optimizer.lower() == "adam":
        opt = keras.optimizers.Adam(learning_rate=1e-3)
    else:
        opt = keras.optimizers.SGD(learning_rate=1e-2, momentum=0.9)

    model_exp.compile(optimizer=opt,
                      loss="binary_crossentropy",
                      metrics=["accuracy", keras.metrics.AUC(name="AUC")])

    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)

    hist = model_exp.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100, batch_size=32,
        callbacks=[es], verbose=0
    )

    # Evaluasi
    y_pred_proba = model_exp.predict(X_test).ravel()
    y_pred = (y_pred_proba >= 0.5).astype(int)

    f1 = f1_score(y_test, y_pred)
    auc_val = roc_auc_score(y_test, y_pred_proba)

    print("Accuracy:", model_exp.evaluate(X_test, y_test, verbose=0)[1])
    print("F1 Score:", f1)
    print("ROC-AUC:", auc_val)
    return hist, f1, auc_val


# Contoh eksperimen
_ = build_and_train(neurons=64, optimizer="adam", dropout=0.4, l2_reg=0.001)
_ = build_and_train(neurons=128, optimizer="sgd", dropout=0.5, l2_reg=0.01)

# =========================================
# STEP 7: ROC Curve (Analisis Threshold)
# =========================================
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
plt.figure()
plt.plot(fpr, tpr, label=f"ROC Curve (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Model Kelulusan")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=120)
plt.show()
