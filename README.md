# ApayaRix

*Spots the transactions that do not belong.*

ApayaRix learns what normal card transactions look like, then flags the ones that look unusual. It builds on the tutorial [Fraud Detection and Anomaly Detection](https://medium.com/@chenycy/fraud-detection-and-anomaly-detection-e65dd11a3146) and uses the same data: 284,807 real, anonymised card transactions, of which 492 are fraud.

![Dashboard](results/dashboard.png)

## Quick start

You need Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard opens with real results straight away. No download or training is needed, because `results/` holds the scored test period and a small copy of what the detector learned.

| Page | What it shows |
|---|---|
| Overview | Total transactions, fraud alerts, suspicious amounts |
| Transaction Monitor | Every transaction, with search, filters and export |
| Fraud Analysis | Risk distribution and patterns in the alerts |
| Model Insights | Precision-recall curves, confusion matrices, model comparison |
| Investigation | One transaction, its anomaly indicators, and your decision |
| Roadmap | What is done and what could come next |

## Train and score

```bash
python -m apayarix train      # downloads 150 MB once, compares all models
python -m apayarix score results/sample_transactions.csv --output scored.csv
```

You can also upload a file in the dashboard. It needs the columns `Time`, `V1` to `V28` and `Amount`. Add `Class` (1 for fraud) if you know the answers.

Run the tests with `python -m pytest`. GitHub Actions runs them on Linux and macOS once the project is on GitHub, using `.github/workflows/ci.yml`.

## Saved decisions

Decisions and notes from the Investigation page are kept in `storage/decisions.db`, a SQLite file on your computer. They survive reloads, restarts and updates to the code. Git ignores the file. To keep it elsewhere, set `APAYARIX_DB` to another path.

Each decision belongs to the contents of a file, not its name. Two different files with the same name never share decisions, and a renamed copy keeps its own.

## API

```bash
python -m uvicorn apayarix.api:app
```

Open http://127.0.0.1:8000/docs to try every endpoint in the browser.

| Endpoint | What it does |
|---|---|
| `GET /health` | Says whether the API is running |
| `GET /model` | The detector in use and its test results |
| `POST /score` | Scores up to 5,000 transactions |
| `GET /transactions` | Lists the test period, most suspicious first |
| `GET /transactions/{id}` | One transaction and its decision |
| `PUT /transactions/{id}/decision` | Records a decision, which the dashboard shows too |

There is no sign-in, so don't open the API to the internet as it is.

### If the dashboard says "Connection error"

The program behind the page has stopped. Look at the last lines in the Terminal window where you started it, then run `python -m streamlit run app.py` again. If training stops suddenly on a Mac, try `OMP_NUM_THREADS=1 python -m apayarix train`.

## Project phases

How ApayaRix grew from a tutorial into the finished project:

| Phase | What changed |
|---|---|
| **1. First version** | Built from the tutorial. Compared five anomaly detectors with a neural network on real card data, split by time. Added a basic one-page dashboard, a command line tool and tests. |
| **2. Mac fix** | The dashboard stopped on a Mac, most likely because PyTorch and scikit-learn clashed. It no longer loads PyTorch and uses a single thread. |
| **3. Redesign** | A dark dashboard with six pages. Added a logistic regression baseline, a quick start that needs no training, and a GitHub Actions workflow. |
| **4. New name** | The project, first called Tattlepenny, became ApayaRix. |
| **5. End product** | Decisions are saved in a database and never mix between files. Added an API, a project license and a checked data license. |

Still open: the GitHub Actions workflow has not run yet, because that needs the project on GitHub.

## Results

Measured on the newest 20% of transactions: 56,746 rows with 74 frauds. No model saw them during training.

| Method | PR-AUC | Fraud caught | Alerts raised |
|---|---|---|---|
| **Local Outlier Factor** (chosen) | 0.40 | 50 of 74 | 102 |
| One-Class SVM | 0.12 | 13 of 74 | 76 |
| Autoencoder | 0.10 | 6 of 74 | 74 |
| K-Means distance | 0.06 | 0 of 74 | 62 |
| Isolation Forest | 0.05 | 2 of 74 | 68 |
| Logistic regression (learns from fraud labels) | 0.70 | 61 of 74 | 159 |
| Neural network (learns from fraud labels) | 0.82 | 62 of 74 | 184 |

![Comparison of methods](results/comparison.png)
![Precision and recall](results/pr_curves.png)

What this shows:

- **Local Outlier Factor is the best anomaly detector here.** About half of its alerts are real fraud. Its PR-AUC ranged from 0.33 to 0.40 when it learned from three different random samples.
- **Labels help a lot.** Even simple logistic regression ranks fraud far better than any detector, because it has seen past fraud. Anomaly detection is for when you have few labels, or want to notice new kinds of fraud.
- **Accuracy would mislead.** Flagging nothing at all is 99.9% accurate on this test set. PR-AUC (1.0 is perfect, about 0.001 is guessing) rewards putting fraud at the top of the list.

## How it works

1. **Clean:** drop exact duplicates, take the log of `Amount`, and turn `Time` into hour of day.
2. **Split by time:** the oldest 60% trains, the next 20% tunes, the newest 20% tests.
3. **Learn normal:** the anomaly detectors train only on transactions not known to be fraud.
4. **Set the alarm:** the threshold flags about 0.2% of the tuning data. Change it with `--alert-rate`.
5. **Choose:** the anomaly detector with the best PR-AUC on the tuning data is saved.

| File | Purpose |
|---|---|
| `apayarix/data.py` | Download, cleaning, features, split |
| `apayarix/detectors.py` | The seven models |
| `apayarix/evaluate.py` | Metrics and threshold |
| `apayarix/pipeline.py` | Training and scoring |
| `apayarix/store.py` | Saved decisions |
| `apayarix/api.py` | API |
| `app.py`, `dashboard/` | Dashboard |

## What differs from the article

- Adds Local Outlier Factor, an autoencoder and logistic regression.
- Splits by time instead of at random, and keeps the test set out of training. The article also uses its test set as validation data.
- K-Means scores the distance to the nearest cluster. The article treats the two cluster numbers as fraud and normal, but those numbers are arbitrary.
- The neural network is built in PyTorch instead of Keras, with a batch size of 256.

## Limits

- The data covers two days in 2013, so treat this as a learning project, not a production system.
- The test set has only 74 frauds, so small differences between methods can be luck. The lines on the first chart show the 95% range.
- `V1` to `V28` are anonymised, so "oddest features" shows which inputs look strange but not what they mean. These are simple distances from normal, not the detector's own reasoning.
- The dashboard shows a recorded test period, not live transactions.
- A flag means unusual, not proven fraud.
- Load only model files you trained yourself, because `joblib` files can run code when opened.

## License

The code is under the [MIT license](LICENSE). The data files in `results/` come from the MLG-ULB [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset and stay under the Open Database License. [DATA_LICENSE.md](DATA_LICENSE.md) explains what that means if you share them.
