# Dataset preparation

The loader accepts CSV or TSV files with `user_id`, `item_id`, and optional
`timestamp` columns. IDs may be strings; they are mapped deterministically.

Place benchmark files under these repository-relative locations:

```text
data/raw/ml-100k/interactions.tsv
data/raw/ml-1m/interactions.tsv
data/raw/douban/interactions.csv
```

Datasets are not included because their original licenses and terms apply.
Record source checksums and preprocessing parameters with any published run.
The smoke configuration does not need downloads.

