# Honest uncertainty with conformal prediction

**Question:** Do 90 percent prediction sets really contain the truth 90 percent of the time?

## Result

![result](figure.png)

| target | coverage | average_set_size |
|---|---|---|
| 0.8 | 0.7704 | 0.7741 |
| 0.9 | 0.8907 | 0.9463 |
| 0.95 | 0.9574 | 1.1315 |
| 0.99 | 0.9963 | 3.1815 |

Coverage lands close to each target. Going from 95% to 99% nearly triples the set size.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

The guarantee is an average over data like the calibration set. It does not hold for each class or each person.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
