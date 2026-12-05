# narcotics-link

Code and result tables for a study of link reconstruction in nationwide institution–patient
over-prescribing networks of medical narcotics (appetite suppressants, zolpidem, propofol) in South Korea,
using a graph autoencoder (GAE) and a weighted variant (W-GAE).

Repository: https://github.com/slypuma/narcotics-link

## Data availability

The raw prescription data come from the Narcotics Information Management System (NIMS) and cannot be shared
(Article 11-5 of the Korean Narcotics Control Act). **No raw data are included in this repository.**
Only the aggregated result tables produced by the code are provided in `results/`.

## Repository structure

```
code/
  script.py           Main experiment: baselines, GAE, W-GAE, weighting controls (W-const, W-norm, W-perm),
                      random and patient-fixed negatives, stratified evaluation, paired tests
  ap\_check.py         Check of how the score computation (float64 inner product vs. float32 sigmoid) affects AP
  Chart\_New\_final.py      Draws Figure 2 from results/table\_protocolA.csv and results/reeval\_per\_seed.csv
  data\_stats.py       Network statistics (Table 2)
results/
  table\_protocolA.csv     Random negatives: AUC and AP (mean (±SD) over five seeds)
  table\_protocolB.csv     Patient-fixed negatives: AUC, AP, MRR, Hits@1/3/10
  table\_stratified.csv    Patient-fixed negatives, stratified by patient isolation in the training graph
  paired\_tests.csv        Paired comparisons (mean difference, 95% CI, paired t-test, Holm-adjusted p)
  reeval\_per\_seed.csv     Per-seed values for all models, protocols, strata and metrics (long format)
requirements.txt
```

## Software environment

Python 3.9.23, PyTorch 2.0.1 (CPU), DGL 1.1.2, NumPy 1.23.5, pandas 2.3.3, SciPy 1.13.1,
scikit-learn 1.6.1, Matplotlib 3.9.4. All experiments were run on CPU.

```
pip install -r requirements.txt
```

DGL and PyTorch builds must match; see the installation guides of both packages.

## Input data format

One CSV per drug class with one row per patient–institution pair:

|column|meaning|
|-|-|
|`source`|patient identifier|
|`target`|institution identifier|
|`weight`|number of prescriptions between the pair during the study period|

Patient and institution identifiers must not overlap (checked by `script.py`).
Set the file paths in `CSV\_PATHS` at the top of `script.py` and `data\_stats.py`.

## How to run

```
python code/check\_versions.py     # record the environment
python code/script.py             # writes reeval\_per\_seed.csv and the summary tables
python code/ap\_check.py           # optional: score-computation check for AP
python code/Chart\_seeds.py        # draws Figure 2 (run in the folder that holds the result CSVs)
```

Seeds are fixed (10, 20, 30, 40, 50). Training settings: two-layer GCN (64 → 32 → 32), ReLU, dropout 0.3,
Adam, learning rate 0.005, 201 epochs, full batch, no validation set; 80/20 random edge split.

## Notes

* Ranking and AUC/AP are computed from the float64 inner product of the node embeddings
(no sigmoid), which avoids tied scores.
* Edge weights are used only in the positive term of the reconstruction loss, not in message passing.

## License

MIT (see `LICENSE`).

