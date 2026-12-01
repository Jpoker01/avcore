# avcore

Python building blocks for authorship verification experiments (data loading, text cleaning, features, classifiers, Optuna tuning, MLflow tracking and evaluation).

## Installation

Python 3.11 is required.

```bash
pip install avcore
```

Optional extras:

- `graph` - integrated syntactic graph features (`avcore.graph`); the spaCy model and the NLTK data have to be installed as well:

  ```bash
  pip install "avcore[graph]"
  python -m spacy download en_core_web_sm
  python -m nltk.downloader punkt_tab wordnet
  ```

  Start Python with `PYTHONHASHSEED=0` - `avcore.graph` refuses any other hash seed, because the WordNet synonyms depend on it.

- `transformer` - fine-tuning of transformer models (`avcore.transformer_training`):

  ```bash
  pip install "avcore[transformer]"
  ```

## Text cleaning and the Python version

`clean_text` uses the HTML parser of the Python standard library, which changed in Python 3.11.14. On Python 3.11.6 - 3.11.13 a text with unterminated markup is cleaned as in the thesis ("I love you </3 so much" gives "I love you 3 so much"). On 3.11.14 and newer the text after "</" is dropped ("I love you "). Python 3.11.13 reproduces the thesis cleaning.

## Development

```bash
uv sync
uv run ruff check
uv run pytest -m "not cerit"
```

Tests marked `cerit` need a GPU, real data or downloaded models and are left out by the command above.

## License

[Unlicense](https://github.com/Jpoker01/avcore/blob/main/LICENSE)