# Ancient Texts Provenance Challenge (Kaggle)

This repository contains the code for the **Ancient Texts Provenance Challenge**, a Kaggle competition for the Deep Learning Practice course. The goal is to build a model that determines the geographical origin of ancient inscriptions based on their textual content.

The primary evaluation metric for the competition is the **Macro F1 Score**.

## Project Overview

This notebook explores two main approaches to solve the text classification problem:

1.  **Traditional ML:** A baseline model using `TfidfVectorizer` (character n-grams) and a `LinearSVC` (Support Vector Machine).
2.  **Transformer Fine-Tuning:** A more advanced approach using a pre-trained Transformer model, `pranaydeeps/Ancient-Greek-BERT`, and fine-tuning it on the competition data.

## Methodology

### 1\. Data Preprocessing

  * **Loading:** The `train.csv` and `test.csv` files are loaded using `pandas`.
  * **Cleaning:** A simple `clean_text` function is applied to:
      * Remove newline (`\n`) and carriage return (`\r`) characters.
      * Normalize and strip excess whitespace.
  * **Splitting:**
      * For the SVM model, `StratifiedKFold` (5 splits) is used for cross-validation.
      * For the Transformer model, a single 80/20 `train_test_split` is used to create a validation set.

### 2\. Approach 1: TF-IDF + LinearSVC (Baseline)

This model serves as a strong and fast baseline.

  * **Vectorization:** `TfidfVectorizer` from `scikit-learn` is used with the following key parameters:
      * `analyzer="char"`
      * `ngram_range=(2, 5)`
      * `max_features=300_000`
      * `sublinear_tf=True`
  * **Model:** A `LinearSVC` (Linear Support Vector Classifier) with `C=2.0` is trained on each fold.
  * **Validation:** The model is validated using 5-fold stratified cross-validation to get a reliable out-of-fold (OOF) F1 score. A final model is then re-trained on all data for submission.

### 3\. Approach 2: Transformer Fine-Tuning

This approach uses the `Hugging Face` ecosystem to fine-tune a model specialized in ancient languages.

  * **Model:** `pranaydeeps/Ancient-Greek-BERT`
      * The notebook also contains commented-out code to experiment with `distilroberta-base` and `xlm-roberta-base`.
  * **Tokenization:** `AutoTokenizer` is used to load the model's tokenizer. Texts are truncated to a `max_length` of 192.
  * **Data Handling:** The `pandas` DataFrames are converted to `Hugging Face datasets.Dataset` objects for efficient processing.
  * **Training:**
      * The `Trainer` API is used for full fine-tuning.
      * The code also includes commented-out explorations for **PEFT (LoRA)** and **head-only fine-tuning** (freezing all layers except the classifier), showing different training strategies considered.
      * **Key Hyperparameters:**
          * `EPOCHS`: 5
          * `LEARNING_RATE`: 2e-5
          * `LR_SCHEDULER_TYPE`: "cosine"
          * `TRAIN_BATCH_SIZE`: 16
          * `VALID_BATCH_SIZE`: 32
          * `WARMUP_RATIO`: 0.1

## 🛠️ How to Use

1.  **Clone the repository:**

    ```bash
    git clone <your-repo-url>
    cd <your-repo-name>
    ```

2.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

    *(You may need to create a `requirements.txt` file based on the imports)*

3.  **Download Data:**

      * Download the competition data from the [Ancient Texts Provenance Challenge Kaggle page](https://www.google.com/search?q=https://www.kaggle.com/competitions/the-ancient-texts-provenance-challenge).
      * Place the `train.csv`, `test.csv`, and `sample_submission.csv` in a directory (e.g., `/input/`). You may need to adjust the file paths in the notebook.

4.  **Run the Notebook:**

      * Open and run the `22f3001839-dlp-nppe1.ipynb` notebook in Jupyter Lab or VS Code.
      * The notebook will train both models and generate a `submission.csv` file.

## Key Dependencies

  * `pandas`
  * `numpy`
  * `scikit-learn`
  * `torch`
  * `transformers`
  * `datasets`
  * `huggingface_hub`
  * `peft` (for LoRA exploration)
  * `accelerate`
