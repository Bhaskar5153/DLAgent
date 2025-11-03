
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler # For demonstration, though Keras Normalization layer is preferred for in-model scaling.

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# --- Configuration and Constants ---
# Define constants based on the context summary.
# The original context describes a tiny dataset ([5, 3]), which is not suitable
# for deep learning. We will generate synthetic data to demonstrate the process
# while mimicking the described structure.
TARGET_COLUMN = "label"
FEATURE_COLUMNS = ["f1", "f2"]
NUM_SAMPLES = 1000  # Number of synthetic samples to generate
TEST_SIZE = 0.2     # Fraction of data to use for validation
RANDOM_STATE = 42   # Random state for data splitting

# Directory and file name for saving the trained model
ARTIFACTS_DIR = "artifacts"
MODEL_SAVE_PATH = os.path.join(ARTIFACTS_DIR, "regression_model.h5")

# --- Data Loading / Generation ---
# The provided context describes a very small dataset ([5, 3]).
# For a practical deep learning example, we generate synthetic data
# that matches the column names and dtypes, but with more samples.
# The 'label' column is 'int64' but the task is 'regression', so we will
# treat these integers as continuous values for regression.
print(f"Generating synthetic data with {NUM_SAMPLES} samples...")
# Feature f1: int64
f1 = np.random.randint(low=0, high=100, size=NUM_SAMPLES)
# Feature f2: float64
f2 = np.random.rand(NUM_SAMPLES) * 100.0

# Label: int64, derived from features, treated as continuous for regression
# Adding some noise and casting to int64 to match context dtype
label = (0.5 * f1 + 1.2 * f2 + np.random.randn(NUM_SAMPLES) * 5).astype(np.int64)

# Create a DataFrame
data = pd.DataFrame({
    "f1": f1,
    "f2": f2,
    TARGET_COLUMN: label
})

# Display first few rows of generated data
print("Synthetic data head:")
print(data.head())
print("\nSynthetic data dtypes:")
print(data.dtypes)

# Separate features (X) and target (y)
X = data[FEATURE_COLUMNS]
y = data[TARGET_COLUMN]

# Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

print(f"\nTraining set size: {len(X_train)} samples")
print(f"Validation set size: {len(X_val)} samples")

# Convert to TensorFlow compatible formats (NumPy arrays)
X_train_np = X_train.to_numpy()
X_val_np = X_val.to_numpy()
y_train_np = y_train.to_numpy()
y_val_np = y_val.to_numpy()

# --- Preprocessing (within the Keras model using Normalization layer) ---
# Keras Normalization layer is preferred for in-model preprocessing,
# especially when deploying the model, as it encapsulates scaling logic.
# It computes mean and variance of features during 'adapt' call.
normalization_layer = keras.layers.Normalization(axis=-1)
# Adapt the layer to the training data to learn mean and variance
normalization_layer.adapt(X_train_np)

# --- Model Architecture Definition ---
# Define a simple Multi-Layer Perceptron (MLP) for tabular regression.
# The input shape is based on the number of feature columns.
# A linear output activation is used for regression tasks.
def build_regression_model(input_shape):
    """
    Builds a simple MLP regression model with a Keras Normalization layer.

    Args:
        input_shape (tuple): The shape of the input features (e.g., (num_features,)).

    Returns:
        tf.keras.Model: Compiled Keras model.
    """
    model = keras.Sequential([
        # Input layer expects numerical features
        keras.Input(shape=input_shape),
        # Normalization layer to scale input features
        normalization_layer,
        # Hidden dense layers with ReLU activation
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.2), # Dropout for regularization
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dropout(0.2),
        # Output layer with linear activation for regression (predicting continuous values)
        keras.layers.Dense(1, activation='linear')
    ])
    return model

# Determine the input shape based on the number of feature columns
input_shape = (len(FEATURE_COLUMNS),)
model = build_regression_model(input_shape)

# Display model summary
print("\nModel Architecture Summary:")
model.summary()

# --- Model Compilation ---
# Compile the model with an appropriate optimizer, loss function, and metrics for regression.
# Adam optimizer is a good default. Mean Squared Error (MSE) is a common loss for regression.
# Mean Absolute Error (MAE) is added as an additional metric for interpretability.
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss=keras.losses.MeanSquaredError(),
    metrics=[keras.metrics.MeanAbsoluteError(), keras.metrics.MeanSquaredError()]
)

# --- Model Training ---
print("\nStarting model training...")

# Define callbacks for better training control
callbacks = [
    # Early stopping to prevent overfitting
    keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True
    ),
    # Model checkpoint to save the best model during training
    keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(ARTIFACTS_DIR, "best_model_checkpoint.h5"),
        monitor='val_loss',
        save_best_only=True,
        save_weights_only=False, # Save the entire model
        verbose=1
    )
]

history = model.fit(
    X_train_np,
    y_train_np,
    epochs=100, # Max epochs, EarlyStopping will stop earlier if no improvement
    batch_size=32,
    validation_data=(X_val_np, y_val_np),
    callbacks=callbacks,
    verbose=1
)

print("\nModel training completed.")

# --- Model Evaluation ---
# Evaluate the trained model on the validation set.
print("\nEvaluating the model on the validation set...")
loss, mae, mse = model.evaluate(X_val_np, y_val_np, verbose=0)

print(f"Validation Loss (MSE): {loss:.4f}")
print(f"Validation MAE: {mae:.4f}")
print(f"Validation MSE: {mse:.4f}")

# --- Model Saving ---
# Create the 'artifacts' directory if it doesn't exist
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# Save the trained model in H5 format
model.save(MODEL_SAVE_PATH)
print(f"\nModel saved to: {MODEL_SAVE_PATH}")

# Optional: Load and test the saved model
# loaded_model = keras.models.load_model(MODEL_SAVE_PATH)
# print("\nTesting saved model with a sample prediction:")
# sample_prediction = loaded_model.predict(X_val_np[:5])
# print("Actual labels:", y_val_np[:5])
# print("Predictions:", sample_prediction.flatten())
