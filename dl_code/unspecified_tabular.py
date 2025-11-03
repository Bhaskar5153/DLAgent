
import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from tensorflow.keras.layers import Dense, Input, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Normalization, StringLookup, IntegerLookup, CategoryEncoding, concatenate

# --- 1. Data Loading (or Placeholder/Dummy Data Generation) ---
# Define the path for your dataset. If not available, dummy data will be generated.
# Replace 'your_data.csv' with the actual path to your CSV file if you have one.
DATA_PATH = r'C:\Users\Priya Bhaskar\practice_genai_projects\deep_learning_automation\DLAgent\data\customer_segmentation.csv' 
TARGET_COLUMN = 'Segmentation'
MODEL_SAVE_DIR = 'artifacts'
MODEL_NAME = 'segmentation_model.h5'

def load_or_generate_data(path, num_samples=8068):
    """
    Loads data from a CSV file if it exists, otherwise generates a synthetic dataset
    matching the structure described in the context summary.

    Args:
        path (str): The file path to load data from.
        num_samples (int): Number of samples to generate if creating dummy data.

    Returns:
        pd.DataFrame: Loaded or generated dataset.
    """
    if os.path.exists(path):
        print(f"Loading data from {path}...")
        df = pd.read_csv(path)
        # Ensure 'ID' is treated as a string to avoid unintended numeric operations
        if 'ID' in df.columns:
            df['ID'] = df['ID'].astype(str)
        print("Data loaded successfully.")
        return df
    else:
        print(f"Data file not found at {path}. Generating dummy data with {num_samples} samples...")
        np.random.seed(42) # for reproducibility

        data = {
            "ID": np.arange(num_samples),
            "Gender": np.random.choice(['Male', 'Female'], num_samples),
            "Ever_Married": np.random.choice(['Yes', 'No'], num_samples),
            "Age": np.random.randint(18, 90, num_samples),
            "Graduated": np.random.choice(['Yes', 'No'], num_samples),
            "Profession": np.random.choice(['Healthcare', 'Engineer', 'Lawyer', 'Artist', 'Doctor', 'Executive', 'Homemaker', 'Marketing', 'Other'], num_samples),
            "Work_Experience": np.random.uniform(0, 20, num_samples),
            "Spending_Score": np.random.choice(['Low', 'Average', 'High'], num_samples),
            "Family_Size": np.random.randint(1, 10, num_samples),
            "Var_1": np.random.choice(['Cat_A', 'Cat_B', 'Cat_C'], num_samples),
            "Segmentation": np.random.choice(['A', 'B', 'C', 'D'], num_samples) # Target column
        }

        df = pd.DataFrame(data)

        # Introduce some missing values for testing imputation
        for col in ['Work_Experience', 'Family_Size', 'Gender', 'Graduated']:
            if col in df.columns:
                missing_indices = np.random.choice(df.index, size=int(num_samples * 0.05), replace=False)
                df.loc[missing_indices, col] = np.nan

        print("Dummy data generated.")
        return df

df = load_or_generate_data(DATA_PATH)

# Separate features and target
X = df.drop(columns=[TARGET_COLUMN, 'ID']) # 'ID' is an identifier, not a feature
y = df[TARGET_COLUMN]

# Identify categorical and numerical features
categorical_features = X.select_dtypes(include='object').columns.tolist()
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# --- 2. Preprocessing ---

# Impute missing values
# For numerical features, use median imputation
# For categorical features, use mode imputation
for col in numerical_features:
    if X[col].isnull().any():
        imputer = SimpleImputer(strategy='median')
        X[col] = imputer.fit_transform(X[[col]]).ravel()

for col in categorical_features:
    if X[col].isnull().any():
        imputer = SimpleImputer(strategy='most_frequent')
        X[col] = imputer.fit_transform(X[[col]]).ravel()

# Encode the target variable
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
num_classes = len(label_encoder.classes_)
print(f"Target classes: {label_encoder.classes_}")
print(f"Number of classes: {num_classes}")

# Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# Convert to TensorFlow datasets for efficient processing, especially with Keras preprocessing layers
# Note: Keras preprocessing layers work best when applied within the model or adapt to a dataset.
# We'll create a dictionary of numpy arrays for Keras Functional API.
train_dict = {
    f"input_{col}": X_train[col].values
    for col in X_train.columns
}

val_dict = {
    f"input_{col}": X_val[col].values
    for col in X_val.columns
}

# --- 3. Model Architecture ---

# Create input layers for each feature
numerical_inputs = {col: Input(shape=(1,), name=f'input_{col}', dtype=tf.float32) for col in numerical_features}
categorical_inputs = {col: Input(shape=(1,), name=f'input_{col}', dtype=tf.string) for col in categorical_features}

# Preprocessing layers
encoded_features = []


# Numerical features preprocessing (Normalization)
for col in numerical_features:
    norm_layer = Normalization(name=f'norm_{col}')
    # Adapt using 2D input shape
    norm_layer.adapt(np.expand_dims(X_train[col].values, axis=-1))
    encoded_features.append(norm_layer(numerical_inputs[col]))

# Categorical features preprocessing (IntegerLookup + CategoryEncoding)
for col in categorical_features:
    # Integer encode categorical strings
    vocab = X_train[col].astype(str).unique()
    lookup_layer = StringLookup(vocabulary=vocab, mask_token=None, num_oov_indices=1, name=f'string_lookup_{col}')
    encoded_int = lookup_layer(categorical_inputs[col])

    # One-hot encode the integer values
    num_tokens = lookup_layer.vocabulary_size()
    one_hot_layer = CategoryEncoding(num_tokens=num_tokens, output_mode='one_hot', name=f'one_hot_{col}')
    encoded_cat = one_hot_layer(encoded_int)

    encoded_features.append(encoded_cat)

# Concatenate all preprocessed features
if encoded_features:
    concatenated_features = concatenate(encoded_features, name='concatenated_features')
else:
    raise ValueError("No features were processed. Check your feature lists.")


# Concatenate all preprocessed features
if encoded_features:
    concatenated_features = concatenate(encoded_features, name='concatenated_features')
else:
    raise ValueError("No features were processed. Check your feature lists.")

# Define the dense layers for the MLP
x = Dense(128, activation='relu', name='hidden_1')(concatenated_features)
x = tf.keras.layers.Dropout(0.3)(x)
x = Dense(64, activation='relu', name='hidden_2')(x)
x = tf.keras.layers.Dropout(0.3)(x)

# Output layer
output_layer = Dense(num_classes, activation='softmax', name='output')(x)

# Create the Keras Functional API model
all_inputs = list(numerical_inputs.values()) + list(categorical_inputs.values())
model = Model(inputs=all_inputs, outputs=output_layer, name='CustomerSegmentationModel')

# Display model summary
model.summary()

# --- 4. Model Compilation ---
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='sparse_categorical_crossentropy', # Use sparse_categorical_crossentropy for integer-encoded labels
              metrics=['accuracy'])

# --- 5. Training Loop (model.fit) ---
# Callbacks for early stopping and model checkpointing
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
checkpoint_filepath = os.path.join(MODEL_SAVE_DIR, MODEL_NAME)
model_checkpoint = ModelCheckpoint(filepath=checkpoint_filepath,
                                   save_best_only=True,
                                   monitor='val_accuracy',
                                   mode='max',
                                   verbose=1)

# Ensure the 'artifacts' directory exists
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

print("\nStarting model training...")
history = model.fit(
    train_dict, y_train,
    epochs=100, # Increased epochs, but early stopping will prevent overfitting
    batch_size=32,
    validation_data=(val_dict, y_val),
    callbacks=[early_stopping, model_checkpoint],
    verbose=1
)
print("Model training finished.")

# --- 6. Evaluation Metrics ---
print("\nEvaluating the model on the validation set...")
loss, accuracy = model.evaluate(val_dict, y_val, verbose=0)
print(f"Validation Loss: {loss:.4f}")
print(f"Validation Accuracy: {accuracy:.4f}")

# Optionally load the best model saved by the checkpoint for final evaluation
# best_model = tf.keras.models.load_model(checkpoint_filepath)
# loss_best, accuracy_best = best_model.evaluate(val_dict, y_val, verbose=0)
# print(f"Best Model Validation Loss: {loss_best:.4f}")
# print(f"Best Model Validation Accuracy: {accuracy_best:.4f}")

# --- 7. Model Saving ---
# The best model has already been saved by ModelCheckpoint callback.
# We can also save the final trained model explicitly if ModelCheckpoint wasn't used for 'save_best_only'.
# For this script, ModelCheckpoint already saved the best, so this is just for demonstration if needed.
# model.save(os.path.join(MODEL_SAVE_DIR, MODEL_NAME))
print(f"\nModel saved to {os.path.join(MODEL_SAVE_DIR, MODEL_NAME)}")



# Create a sample DataFrame with one or more new entries
# Ensure column names and data types match the original features
# --- 8. Prepare Example Data for Prediction ---
print("\nPreparing example data for prediction...")

sample_data = pd.DataFrame({
    "Gender": ["Male", "Female"],
    "Ever_Married": ["Yes", "No"],
    "Age": [35, 28],
    "Graduated": ["Yes", "No"],
    "Profession": ["Engineer", "Artist"],
    "Work_Experience": [3.0, 1.0],
    "Spending_Score": ["Average", "Low"],
    "Family_Size": [3.0, 2.0],
    "Var_1": ["Cat_A", "Cat_B"],
})

sample_input_dict = {
    f"input_{col}": np.asarray(sample_data[col])
    for col in sample_data.columns
}


# Preprocess the sample data (impute if necessary, but assume clean for example)
# For robustness, always ensure consistency in preprocessing steps.
# In this specific case, the Keras preprocessing layers are part of the model,
# so direct DataFrame conversion to dictionary is sufficient.
# sample_input_dict = {col: np.asarray(sample_data[col]) for col in sample_data.columns}

# --- 9. Make Predictions ---
print("\nMaking predictions on example data:")
predictions = model.predict(sample_input_dict)

# Get the predicted class (index with highest probability)
predicted_classes_indices = np.argmax(predictions, axis=1)

# Decode the predicted class indices back to original labels
predicted_segments = label_encoder.inverse_transform(predicted_classes_indices)

for i, segment in enumerate(predicted_segments):
    print(f"Example {i+1}: Predicted Segment = {segment} (Probabilities: {predictions[i]})")

print("\nEnd of script.")
