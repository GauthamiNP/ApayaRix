# Data license

The MIT license in `LICENSE` covers the code. It does not cover the data below.

This project contains information from [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), by the Machine Learning Group of Université Libre de Bruxelles (MLG-ULB). It is made available under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Rights in the individual contents are licensed under the [Database Contents License (DbCL) 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

These files are taken or adapted from that dataset, and are offered under the same ODbL 1.0:

| File | How it was made |
|---|---|
| `results/transactions.parquet` | The newest 20% of transactions, plus an ID and a detector score |
| `results/sample_transactions.csv` | 2,000 normal and 20 fraudulent transactions from that period |
| `results/quickstart.npz` | 30,000 normal training transactions with prepared features, plus averages and scores |

Exact duplicates were removed first. `apayarix/data.py` and `apayarix/pipeline.py` hold every step, and `python -m apayarix train` repeats them.

If you share these files or your own changes to them, keep this notice and the links, and use the ODbL for them too. Commercial use is allowed.

The dataset's authors ask for their work to be cited, including: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.

Checked against the dataset page and both license texts on 27 December 2026. This is a summary, not legal advice.
