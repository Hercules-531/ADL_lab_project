# Next-day AQI forecasting with a two-branch GRU

This PyTorch project forecasts tomorrow's daily mean U.S. AQI for Indian cities. One GRU processes the last 48 hours of observations. A second processes the last 14 days of daily averages. The model combines their final hidden states to predict the change from today's AQI.

## Reproduce the experiment

1. Install the dependencies with `python -m pip install -r requirements.txt`.
2. Download version 1 of [Bhautik Vekariya's Kaggle dataset](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025) and save the ZIP as `data/air-quality-kaggle-v1.zip`. You can also point `--data` at the extracted `INDIA_AQI_COMPLETE_20251126.csv`.
3. Run `python train_gru.py` from the project folder. The script writes the checkpoint, learning curves data, test predictions, and metrics to `results/`.

## Held-out results

The 2025 test set contains 9,570 city-day forecasts across 29 cities. Persistence predicts that tomorrow's AQI will equal today's.

| Model | Test MAE | Test RMSE |
| --- | ---: | ---: |
| Two-branch GRU | **9.68** | **46.40** |
| Hourly-only GRU | 10.12 | 48.39 |
| Daily-only GRU | 11.58 | 48.11 |
| Persistence | 16.20 | 52.10 |

The [lab report](output/pdf/two_branch_gru_report.pdf) includes the architecture diagrams, training curves, and seasonal error analysis. The [training history](results/training_history.csv), [run summary](results/run_summary.json), and [trained checkpoint](results/two_branch_gru.pt) come from the same CPU run.
