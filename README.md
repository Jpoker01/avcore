# avcore

Python package with the building blocks of authorship verification experiments on pairs of English texts.
It covers the whole experiment pipeline - loading and cleaning the data, BoW, TF-IDF and integrated syntactic graph (ISG) features, six classifiers with their Optuna search spaces, resumable tuning, MLflow tracking, evaluation, LLM prompting and the fine-tuning of transformer models.

**Built as part of the diploma thesis 'Authorship verification using selected artificial intelligence methods'**

The package grew out of the shared experiment code of the thesis, whose experiments are in [ai-authorship-verification](https://github.com/Jpoker01/ai-authorship-verification).

## Tech Stack

- **Language:** Python 3.11
- **Data:** pandas and NumPy, pairs in the PAN jsonl format, HTML cleaning with Beautiful Soup
- **Features:**
  - **BoW and TF-IDF:** built from token counts that are computed once, equal to the output of the scikit-learn vectorizers.
  - **ISG:** text2graphapi, spaCy (`en_core_web_sm`) and NLTK, in the `graph` extra.
- **Classifiers:** scikit-learn 1.3.2 (multinomial naive Bayes, logistic regression, LinearSVC, k-nearest neighbors, random forest) and XGBoost
- **Hyperparameter tuning:** Optuna, one SQLite file per study
- **Tracking:** MLflow, with an optional upload to Databricks
- **Transformers:** PyTorch and Hugging Face transformers, in the `transformer` extra
- **LLMs:** the vLLM engine and the tokenizer of the model (with its chat template), both passed in as parameters, so the package itself depends on neither
- **Tooling:** uv, hatchling, ruff, pytest, GitHub Actions

## How it works

The modules follow the order of an experiment:

1. **Data (`avcore.data`)** - reads the pairs file (`id`, `pair` of 2 texts) and the truth file (`id`, `same`), cleans the texts with `clean_text`, splits a validation set off the training pairs and writes the cleaned splits.
2. **Features (`avcore.features`, `avcore.graph`)** - the features of every text are built once, and every trial only selects and weights them:
    * **BoW and TF-IDF** - the token counts of each split are computed once per process and every trial selects its vocabulary from them.
    * **ISG** - the graph vector of every text is built once and saved with a manifest of its settings and data files.
    * **Pair features** - the absolute difference, the element-wise product or the cosine similarity of the two texts.
3. **Classifiers (`avcore.classifiers`)** - the search space and the fixed params of each classifier, and a prediction table with the label and the score of every pair.
4. **Tuning (`avcore.tuning`, `avcore.runs`)** - seeded Optuna studies that resume a killed trial with the same suggestions. `avcore.runs` checks the settings of a study, selects its best trial and finds or removes the result folder of a run.
5. **Evaluation (`avcore.evaluation`)** - accuracy, precision, recall and F1 in percent, and the search for the classification threshold with the highest F1.
6. **Tracking (`avcore.tracking`)** - the context of a run (commit, `uv.lock` hash, package versions and GPU), its local result files and their upload to MLflow.
7. **LLMs (`avcore.llm`)** - prompts filled in from a prompt file, generation in chunks that a restarted run never repeats, and strict parsing of the answers.
8. **Transformers (`avcore.transformer_training`)** - training of a classification head with checkpoints, so a killed trial continues from its last step, and the scoring of pairs.

## Quickstart guide

### Prerequisites
- Python 3.11
- [uv](https://docs.astral.sh/uv/) and Git for development

### Installation

```bash
pip install avcore
```

The `graph` extra adds the ISG features. The spaCy model and the NLTK data are not on PyPI, so they have to be installed separately:

```bash
pip install "avcore[graph]"
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt_tab wordnet
```

The `transformer` extra adds the fine-tuning of transformer models:

```bash
pip install "avcore[transformer]"
```

### Running tests

```bash
git clone https://github.com/Jpoker01/avcore.git
cd avcore
uv sync --extra transformer
uv run --extra transformer ruff check
uv run --extra transformer pytest -m "not needs_downloads"
```

Tests marked `needs_downloads` need the NLTK data of text2graphapi and are left out by the command above. Without the `transformer` extra, the tests of `avcore.transformer_training` and the tests with a real tokenizer are skipped.

## Project structure

* **pyproject.toml** - Dependencies, extras and package configuration
* **uv.lock** - Locked versions of the development environment
* **.env.example** - Template of the `.env` file with the Databricks credentials for the MLflow upload
* **/src/avcore** - The package
  * **data.py** - Loading, cleaning and the train / validation split of the pairs
  * **features.py** - BoW and TF-IDF features and the pair features
  * **graph.py** - ISG vectors, built once and saved
  * **classifiers.py** - The six classifiers, their search spaces and predictions
  * **tuning.py** - Seeded, resumable Optuna studies
  * **runs.py** - Study checks, best trial and result folders of a run
  * **evaluation.py** - Metrics and the threshold search
  * **tracking.py** - Run context, local result files and the MLflow upload
  * **llm.py** - Prompting, generation and answer parsing of the LLM runs
  * **transformer_training.py** - Training and scoring of the transformer classification heads
* **/tests** - pytest tests of every module on small synthetic data (`/data` holds a chat template used by the LLM tests)
* **/.github/workflows/release.yml** - Checks, build and publishing to TestPyPI or PyPI from a release tag

## License

[Unlicense](https://github.com/Jpoker01/avcore/blob/main/LICENSE)