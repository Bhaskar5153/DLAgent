import os
import sys
import re
from google import genai
# from google import generativeai
from dotenv import load_dotenv
from pathlib import Path
import pandas as pd
import sqlalchemy
import PyPDF2

import mimetypes
import json
from typing import Dict, Union, Optional, List, Tuple
from datetime import datetime
import logging

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
confirm = "yes" if GOOGLE_API_KEY else "No"
print(confirm)
MODEL_ID = "gemini-2.5-flash"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif"}
VIDEO_EXTS = {".mp4",".avi", ".mov", ".mkv"}
TEXT_EXTS = {".txt", ".md"}
TABULAR_EXTS = {".csv", ".xlsx", ".xls", ".parquet"}
PDF_EXTS = {".pdf"}

client = genai.Client(api_key=GOOGLE_API_KEY)

class DeepLearningAgent:
    def __init__(self, model_name=MODEL_ID):
        self.client = client
        self.output_dir = Path("dl_code")
        self.output_dir.mkdir(exist_ok=True)


    def load_data_from_data_dir(self, filename: str) -> Union[pd.DataFrame, str, Path]:
        """Load data from root-level 'data/' directory based on file extension."""
        data_dir = Path(__file__).resolve().parent.parent / "data"
        file_path = data_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = file_path.suffix.lower()

        if ext in TABULAR_EXTS:
            if ext == ".csv":
                return pd.read_csv(file_path)
            elif ext in [".xlsx", ".xls"]:
                return pd.read_excel(file_path)
            elif ext == ".parquet":
                return pd.read_parquet(file_path)

        elif ext in TEXT_EXTS:
            return file_path.read_text(encoding="utf-8")

        elif ext in PDF_EXTS:
            import PyPDF2
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                return "\n".join([page.extract_text() for page in reader.pages])

        elif ext in IMAGE_EXTS:
            return file_path  # Return path for downstream image handling

        else:
            raise ValueError(f"Unsupported file type: {ext}")


    def load_sql(self, connection: str, sql_query: str) -> pd.DataFrame:
        """Loads a SQL query result into a DataFrame.
        Requires sqlalchemy: returns DataFrame or raise the error if not available.
        """
        if not sqlalchemy:
            raise ImportError("SQLALCHEMY is not installed.")
        engine = sqlalchemy.create_engine(connection)
        with engine.connect() as conn:
            return pd.read_sql(sql_query, conn)
        



    def infer_modality(self, data_source: pd.DataFrame):
        """Infer modality from a Dataframe instance or a file path.
        SQL dict pattern: {"connection": postgresql://...", "sql_query": SELECT * FROM table"} -> loads the DataFrame, treated as tabular.
        Returns one of: tabular, image, video, text, pdf or unknown
        """

        if isinstance(data_source, dict) and {"connection", "sql_query"}.issubset(data_source.keys()):
            try:
                df = self.load_sql(data_source["connection"], data_source["sql_query"])
                return "tabular" # loaded into DF internally

            except Exception:
                return "unknown"
        
        if isinstance(data_source, pd.DataFrame):
            return "tabular"
        
        path = Path(str(data_source))
        if not path.exists():
            return "unknown"
        
        ext = path.suffix().lower()
        if ext in IMAGE_EXTS:
            return "image"
        if ext in VIDEO_EXTS:
            return "video"
        if ext in TEXT_EXTS:
            return "text"
        if ext in PDF_EXTS:
            return "pdf"
        if ext in TABULAR_EXTS:
            return "tabular"
        # try mime type as fallback
        mime = mimetypes.guess_type(str(path))[0] or ""
        if mime.startswith("image/"):
            return "image"
        if mime.startswith("video/"):
            return "video"
        if mime.startswith("text/"):
            return "text"
        return "unknown"
    
    def summarize_data(self, data_source: Union[pd.DataFrame, str], target_column: Optional[str]=None) -> str:
        """Produce a small structured summary for inclusion in prompt."""
        modality = self.infer_modality(data_source=data_source)
        summary = {"modality": modality}

        if modality == "tabular" and isinstance(data_source, pd.DataFrame):
            df = data_source  # ✅ Correct assignment
            summary.update({
                "shape": df.shape,
                "columns": list(df.columns)[:20],
                "dtypes": {c: str(df[c].dtype) for c in df.columns[:20]},
                "target_column": target_column
            })
        else:
            if isinstance(data_source, (str, Path)):
                path = Path(str(data_source))
                summary["file_name"] = path.name
                summary["file_size_bytes"] = path.stat().st_size if path.exists() else None

        return json.dumps(summary, indent=2)

    
    def choose_task(self, modality: str, df: Optional[pd.DataFrame] = None, target_column: Optional[str] = None, tast_hint: Optional[str] = None) -> str:
        """Heuristic selection of the task: User can override with task_hint.
        """
        if tast_hint:
            return tast_hint.strip().lower()
        if modality == "image":
            return "image_classification"
        if modality == "video":
            return "video_classification"
        if modality == "text":
            return "text_classification"
        if modality == "pdf":
            return "text_extraction_classification"
        if modality == "tabular":
            if df is not None and target_column and target_column in df.columns:
                if pd.api.types.is_numeric_dtype(df[target_column]):
                    return "regression"
                else:
                    return "classification"
            return "Unspecified_tabular"
        return "generic_model"
    
    def build_prompt(self, summary: str, task: str) -> str:
        logging.info("Building prompt")
        return f"""
    You are an expert in deep learning with deep subject knowledge and analyze the provided context to solve it using Tensorflow/keras code to train the models.
    Context summary (JSON):
    {summary}
    Detected task: {task}

    Requirements:
    - Produce a SINGLE Python file implementing end-to-end training with Tensorflow and keras. Include the logging in the code. avoid markdown format ``` or ``` python.
    - Include: data loading (or placeholders), preprocessing, model architecture, training loop (model.fit), evaluation metrics, and model saving.
    - Insert concise explanatory comments ABOVE each logical block (imports, data loading, preprocessing, model definition, compilation, training, evaluation, saving).
    - Keep filename concept (do NOT output the filename itself, only code). The orchestrator will name the file.
    - Use best-practice patterns for the given task.
    - If data path specifics are uncertain, create placeholder variables and clearly mark them.
    - Avoid any external secrets. Use os.getenv only when needed.
    - Provide minimal yet clear docstrings for custom functions.
    - Use modern keras (tf.keras) APIs.
    - Save the created model with .h5 extension.
    - Create the folder named 'artifacts' in the top level directory and store the model in it.

    Tabular Data Handling:
    - Always identify categorical and numerical features using pandas dtype inspection.
    - Use `SimpleImputer` with strategy='median' for numerical and 'most_frequent' for categorical columns.
    - Use `Normalization` for numerical features and `StringLookup + CategoryEncoding` for categorical features.
    - Ensure `CategoryEncoding` includes `num_tokens`, derived from `StringLookup.vocabulary_size()`.
    - Use `StringLookup` (not IntegerLookup) for string-based categorical columns.
    - When adapting preprocessing layers, use 2D input shape: `np.expand_dims(column.values, axis=-1)`.
    - Match model input layer names with training dictionary keys using `input_<column>` convention.
    - Ensure all input tensors are cast to appropriate TensorFlow dtypes: `tf.float32`, `tf.int32`, or `tf.string`.
    - If the target column is not explicitly provided, infer it from the data context and clearly use it in the model pipeline.
    - Ensure prediction inputs follow the same input naming convention and preprocessing logic.

    Robustness:
    - Raise clear exceptions if no features are processed or if input mismatches occur.
    - Include early stopping and model checkpointing callbacks.
    - Ensure validation and prediction inputs are structured consistently with training inputs.
    """.strip()

    

    def generate_code_with_llm(self, prompt: str) -> str:
        logging.info("Calling Gemini LLM with prompt:")
        logging.debug(f"\n{'-'*40}\n{prompt}\n{'-'*40}")

        if not self.client:
            raise RuntimeError("LLM is not configured")

        try:
            
            response = self.client.models.generate_content(model=MODEL_ID, contents=prompt)
            logging.info("LLM response received")
        except Exception as e:
            logging.error(f"LLM call failed: {e}", exc_info=True)
            raise

        # Log raw response object
        logging.debug(f"Raw response object: {response}")

        # Try direct text
        if hasattr(response, "text") and response.text:
            logging.info("LLM returned direct text")
            logging.debug(f"Generated code preview:\n{response.text[:300]}")
            return response.text

        # Try candidate parts
        collected = []
        for cand in getattr(response, "candidates", []):
            logging.debug(f"Candidate: {cand}")
            for part in cand.get("content", {}).get("parts", []):
                if "text" in part:
                    collected.append(part["text"])

        if collected:
            logging.info("LLM returned candidate parts")
            logging.debug(f"Generated code preview:\n{collected[0][:300]}")
            return "\n".join(collected)

        logging.warning("LLM returned no usable text")
        raise RuntimeError("LLM returned no usable text")

    

    
    def fallback_code(self, task: str) -> str:
        """Provide minimal keras code if LLM generation fails."""
        return ("""# Fallback minimal tf script""")
    
    

    def build_filename_slug(self, task: str, summary: str, data_path: str) -> str:
        """
        Create a filename slug that includes:
        - Data filename prefix (without extension)
        - Concise task/modality slug
        - Timestamp for uniqueness
        """
        # Extract base name from data path
        data_filename = os.path.splitext(os.path.basename(data_path))[0]

        # Extract modality from summary
        modality_match = re.search(r'"modality"\s*:\s*"(.*?)"', summary)
        modality = modality_match.group(1) if modality_match else "data"

        # Build slug from task and modality
        base_tokens = [t for t in re.split(r'[_\-]+', task) if t]
        if modality not in base_tokens:
            base_tokens.append(modality)
        slug = "_".join(base_tokens[:4])  # limit length
        slug = re.sub(r'[^a-zA-Z0-9_]', '', slug).lower()

        # Add timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Final filename
        return f"{data_filename}_{slug}_{timestamp}.py"

    

    def save_code(self, code: str, filename: str) -> Path:
        """Write generated code to dl_code/ directory."""
        out_path = self.output_dir / filename
        out_path.write_text(code, encoding='utf-8')
        return out_path
    
    def generate(self, data_source: Union[pd.DataFrame, str], task_hint: Optional[str]=None, target_column: Optional[str]=None) -> Path:
        """Main orchestration method
        1. Summarize the data
        2. Infer task
        3. Build prompt & query LLM
        4. Create filename & save
        Returns path to saved file.
        """

        df_obj = data_source if isinstance(data_source, pd.DataFrame) else None
        modality = self.infer_modality(data_source=data_source)
        summary = self.summarize_data(data_source=data_source, target_column=target_column)
        task = self.choose_task(modality=modality, df=df_obj, target_column=target_column, tast_hint=task_hint)
        prompt = self.build_prompt(summary=summary, task=task)

        try:
            code = self.generate_code_with_llm(prompt=prompt)
            logging.info("Code generation succeeded")
        except Exception as e:
            logging.error(f"LLM generation failed: {e}", exc_info=True)
            code = self.fallback_code(task=task) + f"\n# LLM generation failed: {e}\n"
            

        filename = self.build_filename_slug(task=task, summary=summary, data_path=self.data_path)

        return self.save_code(code=code, filename=filename)
    

if __name__ == "__main__":
    logging.info("Running DeepLearningAgent from __main__")

    agent = DeepLearningAgent()

    try:
        # Replace with your actual filename in the /data folder
        filename = r"C:\Users\Priya Bhaskar\practice_genai_projects\deep_learning_automation\DLAgent\data\customer_segmentation.csv"  # or any .xlsx, .pdf, .txt, .png, etc.
        agent.data_path = filename
        data = agent.load_data_from_data_dir(filename)

        # Let Gemini infer the target column from context
        path = agent.generate(data_source=data, target_column=None)
        logging.info(f"Generated code saved to: {path}")

    except Exception as e:
        logging.error(f"Execution failed: {e}", exc_info=True)

    
        


            

