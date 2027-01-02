# Does the prediction need the graph?

Code and results for Section 4 of the gnninspect paper.

```bash
pip install "torch==2.9.1" "torch-geometric==2.8.1"
python explanation_study.py --data data --set Cora --out n_Cora.json      # also CiteSeer, PubMed
python summarise.py                                                       # reads n_*.json here
python score_drop.py data .                                               # no-graph control and scores
```

| file | content |
| --- | --- |
| `explanation_study.py`, `model.py` | train, explain, keep or mask edges |
| `score_drop.py` | the same predictions without any edges, masked and rebuilt |
| `n_*.json`, `score_drop.json` | one record per prediction |
| `masking_results.txt`, `score_drop.txt`, `groups.txt` | the summaries quoted in the paper |
