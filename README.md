# Customer sentiment in product reviews

## Streamlit app

From the project root, with the project’s Python environment active:

```sh
python -m pip install -r requirements.txt
cp -n .env.example .env
python -m streamlit run webapp.py
```

Set `GEMINI_API_KEY` in `.env` to enable predictions. You can also set
`GEMINI_API_KEY` or `GOOGLE_API_KEY` in the environment. The default model is
`gemini-flash-latest`. Set `GEMINI_MODEL` to select another Gemini model.

## Experiments

Install the experiment dependencies:

```sh
python -m pip install -r requirements-experiments.txt
```

If the dataset is missing, download the Amazon Fashion **reviews** from the
[Amazon Review Data page](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/),
decompress the archive, and place the JSON file at
`data/fashion_data/AMAZON_FASHION.json`. The loader expects one JSON object per
line, with `overall` and `reviewText` fields.

Run the experiments from the project root:

```sh
python -m eda.main
python -m vader.main
python -m bert.main
python -m llm.main
python -m evaluator.main
```

The custom VADER analyzer uses the included `vader_lexicon.txt`. BERT downloads its model
from Hugging Face. The LLM experiment requires the same Gemini configuration
as the app and sends one API request per test review. The evaluator reads
`results/llm/_data.csv`. The experiment commands write reports and charts
under `results/` and can replace existing output files.

The custom VADER analyzer normalizes joined modifiers such as `verygood`,
`reallybad`, and `notgood` before scoring, preserving intensity and negation.
It only splits a recognized modifier followed by a known sentiment word and
leaves existing lexicon entries unchanged. This is a targeted English spacing
correction, not a general spelling corrector.
Run its regression checks (with the experiment dependencies installed):

```sh
python -m unittest discover -s tests
```
