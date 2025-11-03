import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import os
import logging

# Configure logging to provide informative messages during execution.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Placeholder for data path and model saving configuration.
# Users should replace "customer_segmentation.csv" with their actual data file path.
DATA_PATH = r"C:\Users\Priya Bhaskar\practice_genai_projects\deep_learning_automation\DLAgent\data\customer_segmentation.csv"
MODEL_DIR = "artifacts"
MODEL_NAME = "customer_segmentation_model.h5"
# The target column is inferred as 'Segmentation' based on context analysis,
# as it's the last 'object' type column typically used for classification.
TARGET_COLUMN = "Segmentation"

def build_model(
    input_features_metadata,
    num_classes,
    dense_units=[128, 64],
    dropout_rate=0.3
):
    """
    Builds a functional Keras model for tabular data classification.

    Args:
        input_features_metadata (dict): A dictionary where keys are input names (e.g., 'input_Age')
                                        and values are tuples of (input_layer, processed_output_tensor)
                                        for each feature.
        num_classes (int): The number of unique classes in the target variable.
        dense_units (list): A list of integers specifying the number of units in each dense layer.
        dropout_rate (float): The dropout rate to apply after dense layers.

    Returns:
        tf.keras.Model: The compiled Keras model.

    Raises:
        ValueError: If no input features metadata is provided to build the model.
    """
    if not input_features_metadata:
        raise ValueError("No input features metadata provided to build the model.")

    input_layers = []
    processed_features = []

    # Iterate through the metadata to collect input layers and their processed outputs.
    for feature_name, (input_layer, processed_output) in input_features_metadata.items():
        input_layers.append(input_layer)
        processed_features.append(processed_output)

    # Concatenate all processed features into a single tensor.
    if len(processed_features) > 1:
        x = layers.concatenate(processed_features)
    else:
        x = processed_features[0] # If only one feature, no concatenation needed.

    # Add dense (fully connected) layers with ReLU activation and dropout for regularization.
    for units in dense_units:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(dropout_rate)(x)

    # Output layer for multi-class classification, using softmax activation for probabilities.
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    # Create the functional Keras model.
    model = keras.Model(inputs=input_layers, outputs=outputs)
    return model


def main():
    """
    Main function to orchestrate data loading, preprocessing, model training, and evaluation.
    """
    logging.info("Starting customer segmentation model training process.")

    # Create the 'artifacts' directory to store the trained model.
    os.makedirs(MODEL_DIR, exist_ok=True)
    logging.info(f"Ensured '{MODEL_DIR}' directory exists.")

    # Data Loading
    # This block provides a placeholder for loading actual data.
    # If the DATA_PATH points to a valid CSV, it will be loaded.
    # Otherwise, a dummy DataFrame matching the context will be generated for demonstration.
    try:
        # Attempt to load the actual data file.
        df = pd.read_csv(DATA_PATH)
        logging.info(f"Data loaded from {DATA_PATH}.")
    except FileNotFoundError:
        logging.warning(f"Data file not found at {DATA_PATH}. Generating dummy data for demonstration.")
        # Generate dummy data if the file is not found, ensuring the script can still run.
        data = {
            "ID": range(8068),
            "Gender": np.random.choice(["Male", "Female"], 8068),
            "Ever_Married": np.random.choice(["Yes", "No", np.nan], 8068, p=[0.4, 0.5, 0.1]),
            "Age": np.random.randint(18, 90, 8068),
            "Graduated": np.random.choice(["Yes", "No", np.nan], 8068, p=[0.6, 0.3, 0.1]),
            "Profession": np.random.choice(["Healthcare", "Engineer", "Lawyer", "Artist", "Doctor", "Executive", "Marketing", np.nan], 8068, p=[0.15, 0.15, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1]),
            "Work_Experience": np.random.uniform(0, 15, 8068).astype(int),
            "Spending_Score": np.random.choice(["Low", "Average", "High"], 8068),
            "Family_Size": np.random.uniform(1, 7, 8068).astype(int),
            "Var_1": np.random.choice(["Cat_A", "Cat_B", "Cat_C", np.nan], 8068, p=[0.3, 0.3, 0.3, 0.1]),
            "Segmentation": np.random.choice(["A", "B", "C", "D"], 8068)
        }
        df = pd.DataFrame(data)
        # Introduce some NaN values as per context's float64 for Work_Experience, Family_Size
        df.loc[df.sample(frac=0.05).index, 'Work_Experience'] = np.nan
        df.loc[df.sample(frac=0.05).index, 'Family_Size'] = np.nan
    except Exception as e:
        logging.error(f"Error loading data: {e}")
        return

    logging.info(f"Data loaded with shape: {df.shape}")
    logging.info(f"Columns: {df.columns.tolist()}")
    logging.info(f"Target column inferred: {TARGET_COLUMN}")

    # Separate features (X) and target (y). 'ID' column is dropped as it's an identifier.
    X = df.drop(columns=[TARGET_COLUMN, "ID"])
    y = df[TARGET_COLUMN]

    # Identify numerical and categorical features based on pandas dtypes.
    numerical_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(include='object').columns.tolist()

    logging.info(f"Numerical features identified: {numerical_features}")
    logging.info(f"Categorical features identified: {categorical_features}")

    # Raise an exception if no features are identified for processing.
    if not numerical_features and not categorical_features:
        raise ValueError("No features identified for processing. Check data types and columns.")

    # Data Preprocessing - Imputation for missing values.
    # Imputation is done on the full dataset before splitting to ensure consistent vocabulary for categorical features.
    for col in numerical_features:
        imputer = SimpleImputer(strategy='median')
        X[col] = imputer.fit_transform(X[[col]]).ravel()
        logging.info(f"Imputed numerical column '{col}' with median strategy.")

    for col in categorical_features:
        imputer = SimpleImputer(strategy='most_frequent')
        X[col] = imputer.fit_transform(X[[col]]).ravel()
        logging.info(f"Imputed categorical column '{col}' with most frequent strategy.")

    # Target Preprocessing
    # The target variable (string labels) is encoded into integers using StringLookup.
    target_lookup = layers.StringLookup(output_mode='int')
    target_lookup.adapt(y.values)
    y_encoded = target_lookup(tf.constant(y.values, dtype=tf.string)).numpy()
    num_classes = target_lookup.vocabulary_size()
    logging.info(f"Target '{TARGET_COLUMN}' encoded. Number of classes: {num_classes}")

    # Split data into training and validation sets. Stratification ensures class distribution is preserved.
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    logging.info(f"Data split into training ({len(X_train)} samples) and validation ({len(X_val)} samples).")

    # Keras Preprocessing Layers Setup
    # This dictionary will store the Keras Input layer and its corresponding processed tensor for each feature.
    feature_preprocessing_metadata = {}

    # Numerical features processing: Normalization.
    for col in numerical_features:
        input_name = f"input_{col}"
        # Define a Keras Input layer for the numerical feature, expecting float32.
        input_tensor = keras.Input(shape=(1,), name=input_name, dtype=tf.float32)

        # Initialize and adapt a Normalization layer to the training data.
        normalizer = layers.Normalization(axis=None)
        # Use np.expand_dims to make the data 2D as required by Keras preprocessing layers.
        normalizer.adapt(np.expand_dims(X_train[col].values, axis=-1).astype(np.float32))
        
        # Apply the normalizer to the input tensor.
        processed_tensor = normalizer(input_tensor)
        feature_preprocessing_metadata[input_name] = (input_tensor, processed_tensor)
        logging.info(f"Added Normalization for numerical feature: {col}")

    # Categorical features processing: StringLookup + CategoryEncoding.
    for col in categorical_features:
        input_name = f"input_{col}"
        # Define a Keras Input layer for the categorical feature, expecting strings.
        input_tensor = keras.Input(shape=(1,), name=input_name, dtype=tf.string)

        # Initialize and adapt a StringLookup layer to map strings to integers.
        lookup = layers.StringLookup(output_mode="int")
        lookup.adapt(np.expand_dims(X_train[col].values, axis=-1))
        vocab_size = lookup.vocabulary_size() # Get the vocabulary size for CategoryEncoding.

        # Initialize and apply a CategoryEncoding layer to convert integer indices to one-hot vectors.
        encoder = layers.CategoryEncoding(output_mode="one_hot", num_tokens=vocab_size)
        processed_tensor = encoder(lookup(input_tensor))
        feature_preprocessing_metadata[input_name] = (input_tensor, processed_tensor)
        logging.info(f"Added StringLookup and CategoryEncoding for categorical feature: {col} with {vocab_size} tokens.")

    # Check if any features were processed, raising an error if not.
    if not feature_preprocessing_metadata:
        raise RuntimeError("No features were processed. Check your feature lists and preprocessing logic.")

    # Model Architecture
    model = build_model(feature_preprocessing_metadata, num_classes)
    logging.info("Model architecture built successfully.")
    # Log the model summary for inspection.
    model.summary(print_fn=logging.info)

    # Model Compilation
    # Use Adam optimizer, SparseCategoricalCrossentropy loss (since target is integer-encoded),
    # and SparseCategoricalAccuracy for metrics.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")]
    )
    logging.info("Model compiled with Adam optimizer, SparseCategoricalCrossentropy loss, and accuracy metric.")

    # Helper function to create input dictionaries for training and validation.
    # This ensures consistency in input structure.
    def create_input_dict(data_frame, numerical_cols, categorical_cols):
        input_dict = {}
        for col in numerical_cols:
            input_dict[f"input_{col}"] = tf.constant(data_frame[col].values.astype(np.float32), dtype=tf.float32)
        for col in categorical_cols:
            input_dict[f"input_{col}"] = tf.constant(data_frame[col].values.astype(str), dtype=tf.string)
        return input_dict

    train_input_dict = create_input_dict(X_train, numerical_features, categorical_features)
    val_input_dict = create_input_dict(X_val, numerical_features, categorical_features)

    # Callbacks for robust training:
    # EarlyStopping prevents overfitting by stopping training when validation loss stops improving.
    early_stopping_callback = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10, # Number of epochs with no improvement after which training will be stopped.
        restore_best_weights=True # Restore model weights from the epoch with the best value of the monitored quantity.
    )
    # ModelCheckpoint saves the best model based on validation loss during training.
    model_checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "best_" + MODEL_NAME),
        monitor="val_loss",
        save_best_only=True, # Only save when the monitored quantity is at its minimum.
        verbose=1
    )
    logging.info("Callbacks initialized (EarlyStopping, ModelCheckpoint).")

    # Training Loop
    logging.info("Starting model training...")
    history = model.fit(
        train_input_dict,
        y_train,
        epochs=100,  # Maximum number of epochs, EarlyStopping will typically stop it earlier.
        batch_size=32,
        validation_data=(val_input_dict, y_val),
        callbacks=[early_stopping_callback, model_checkpoint_callback],
        verbose=2 # Log output per epoch.
    )
    logging.info("Model training finished.")

    # Evaluation Metrics
    logging.info("Evaluating model on the validation set...")
    loss, accuracy = model.evaluate(val_input_dict, y_val, verbose=0)
    logging.info(f"Validation Loss: {loss:.4f}, Validation Accuracy: {accuracy:.4f}")

    # Model Saving
    final_model_path = os.path.join(MODEL_DIR, MODEL_NAME)
    model.save(final_model_path)
    logging.info(f"Model saved to: {final_model_path}")

    # Example of prediction for demonstrating consistency in input structure.
    logging.info("Demonstrating prediction with a sample from validation set.")
    sample_index = np.random.randint(0, len(X_val))
    sample_X = X_val.iloc[[sample_index]] # Select a single row as a DataFrame.
    sample_y_true_encoded = y_val[sample_index]
    
    # Prepare the sample input in the same dictionary format as training.
    sample_input_dict = create_input_dict(sample_X, numerical_features, categorical_features)
    
    # Make a prediction.
    predictions = model.predict(sample_input_dict)
    predicted_class_idx = np.argmax(predictions, axis=1)[0]
    
    # Retrieve the original string labels for better interpretability.
    target_vocab = target_lookup.get_vocabulary()
    true_label = target_vocab[sample_y_true_encoded]
    predicted_label = target_vocab[predicted_class_idx]
    
    logging.info(f"Sample true label: {true_label} (encoded: {sample_y_true_encoded})")
    logging.info(f"Sample predicted label: {predicted_label} (encoded: {predicted_class_idx})")
    logging.info(f"Prediction probabilities: {predictions[0]}")


if __name__ == "__main__":
    main()