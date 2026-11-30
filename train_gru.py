"""Train a two-branch GRU to forecast the next day's mean U.S. AQI."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
CSV_NAME = "INDIA_AQI_COMPLETE_20251126.csv"
FEATURES = [
    "US_AQI", "PM2_5_ugm3", "PM10_ugm3", "NO2_ugm3", "SO2_ugm3", "O3_ugm3", "CO_ugm3",
    "Temp_2m_C", "Humidity_Percent", "Wind_Speed_10m_kmh", "Precipitation_mm",
    "Latitude", "Longitude",
]
HOURS, DAYS, MIN_HOURS = 48, 14, 18
VALIDATION_START, TEST_START = pd.Timestamp("2024-07-01"), pd.Timestamp("2025-01-01")
HIDDEN, BATCH_SIZE, PATIENCE, SEED = 32, 256, 4, 42
LEARNING_RATE = 0.001
EXPERIMENTS = {
    "Two-branch GRU": ("hourly", "daily"),
    "Hourly-only GRU": ("hourly",),
    "Daily-only GRU": ("daily",),
}


class ForecastGRU(nn.Module):
    def __init__(self, branches=EXPERIMENTS["Two-branch GRU"]):
        super().__init__()
        self.encoders = nn.ModuleDict({
            name: nn.GRU(len(FEATURES), HIDDEN, batch_first=True) for name in branches
        })
        self.output = nn.Linear(len(branches) * HIDDEN, 1)

    def forward(self, hourly, daily):
        histories = {"hourly": hourly, "daily": daily}
        states = [encoder(histories[name])[1][-1] for name, encoder in self.encoders.items()]
        return self.output(torch.cat(states, dim=1)).squeeze(-1)


def read_data(path):
    options = {"usecols": ["City", "Datetime", *FEATURES], "parse_dates": ["Datetime"]}
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive, archive.open(CSV_NAME) as csv_file:
            data = pd.read_csv(csv_file, **options)
    else:
        data = pd.read_csv(path, **options)

    if (data[["City", "Datetime"]].isna().any().any()
            or data.duplicated(["City", "Datetime"]).any()
            or not data["Datetime"].eq(data["Datetime"].dt.floor("h")).all()):
        raise ValueError("Expected one row per city and whole-hour timestamp.")
    return data


def make_windows(data):
    keys, hourly_windows, daily_windows, targets = [], [], [], []
    for city, rows in data.groupby("City"):
        first = rows["Datetime"].min().normalize()
        last = rows["Datetime"].max().normalize() + pd.Timedelta(hours=23)
        hourly = rows.set_index("Datetime")[FEATURES].reindex(pd.date_range(first, last, freq="h"))
        by_day = hourly.groupby(hourly.index.normalize())
        daily = by_day.mean().where(by_day.count() >= MIN_HOURS)
        hour_values = hourly.to_numpy(dtype=np.float32).reshape(-1, 24, len(FEATURES))
        day_values = daily.to_numpy(dtype=np.float32)

        for i, target_date in enumerate(daily.index[DAYS:], start=DAYS):
            past_hours = hour_values[i - HOURS // 24:i].reshape(HOURS, len(FEATURES))
            past_days = day_values[i - DAYS:i]
            target = day_values[i, 0]
            if np.isfinite(past_hours).all() and np.isfinite(past_days).all() and np.isfinite(target):
                keys.append((city, target_date))
                hourly_windows.append(past_hours)
                daily_windows.append(past_days)
                targets.append(target)

    if not keys:
        raise ValueError("No complete hourly and daily input windows were found.")
    return (
        pd.DataFrame(keys, columns=["City", "Date"]),
        np.stack(hourly_windows),
        np.stack(daily_windows),
        np.array(targets, dtype=np.float32),
    )


def scale_windows(windows, train_mask):
    training = windows[train_mask]
    mean = training.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    scale = training.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    scale[scale == 0] = 1
    return torch.from_numpy((windows - mean) / scale), torch.from_numpy(mean), torch.from_numpy(scale)


@torch.inference_mode()
def predict(model, inputs, last_aqi, aqi_scale, device):
    model.eval()
    hourly, daily = inputs
    changes = [
        model(h.to(device), d.to(device)).cpu()
        for h, d in zip(hourly.split(BATCH_SIZE), daily.split(BATCH_SIZE))
    ]
    return np.maximum(0, last_aqi + torch.cat(changes).numpy() * aqi_scale)


def errors(actual, forecasts):
    residuals = actual.astype(np.float64) - forecasts
    return {"mae": float(np.abs(residuals).mean()), "rmse": float(np.sqrt(np.square(residuals).mean()))}


def train_model(name, train_data, validation, aqi_scale, epochs, device):
    torch.manual_seed(SEED)
    model = ForecastGRU(EXPERIMENTS[name]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    loss_fn = nn.MSELoss()
    val_inputs, val_last, val_actual = validation
    history = []
    best_epoch, best_mae = 0, float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_squared_error = 0.0
        for hourly, daily, change in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(hourly.to(device), daily.to(device)), change.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_squared_error += loss.item() * len(change)

        train_rmse = np.sqrt(train_squared_error / len(train_data)) * aqi_scale
        val = errors(val_actual, predict(model, val_inputs, val_last, aqi_scale, device))
        history.append({
            "model": name, "epoch": epoch, "train_rmse": float(train_rmse),
            "val_mae": val["mae"], "val_rmse": val["rmse"],
        })
        print(f"{name:17} | epoch {epoch:2d} | train RMSE {train_rmse:6.2f} | "
              f"val MAE {val['mae']:6.2f}", flush=True)
        if val["mae"] < best_mae:
            best_epoch, best_mae = epoch, val["mae"]
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, history, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/air-quality-kaggle-v1.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = read_data(args.data)
    print(f"{len(data):,} hourly rows | {data['City'].nunique()} cities | {device}", flush=True)
    keys, hourly, daily, actual = make_windows(data)
    dates = keys["Date"]
    train = (dates < VALIDATION_START).to_numpy(copy=True)
    val = ((dates >= VALIDATION_START) & (dates < TEST_START)).to_numpy(copy=True)
    test = (dates >= TEST_START).to_numpy(copy=True)
    if not all(mask.any() for mask in (train, val, test)):
        raise ValueError("The archive must supply complete windows in all three date splits.")
    assert dates[train].max() < dates[val].min() <= dates[val].max() < dates[test].min()

    last_aqi = daily[:, -1, 0].copy()
    hour_input, hour_mean, hour_scale = scale_windows(hourly, train)
    day_input, day_mean, day_scale = scale_windows(daily, train)
    del hourly, daily
    aqi_scale = day_scale[0].item()
    change = torch.from_numpy((actual - last_aqi) / aqi_scale)
    train_data = TensorDataset(hour_input[train], day_input[train], change[train])
    validation = ((hour_input[val], day_input[val]), last_aqi[val], actual[val])
    test_inputs = (hour_input[test], day_input[test])
    prediction_table = keys.loc[test].assign(Actual=actual[test], Persistence=last_aqi[test])
    summary = {
        "hourly_records": len(data), "cities": data["City"].nunique(),
        "first_observation": str(data["Datetime"].min().date()),
        "last_observation": str(data["Datetime"].max().date()),
        "device": str(device), "torch": torch.__version__, "features": FEATURES,
        "hours": HOURS, "days": DAYS, "min_hours": MIN_HOURS,
        "hidden_size": HIDDEN, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "epochs": args.epochs, "patience": PATIENCE, "seed": SEED,
        "splits": {
            name: {"count": int(mask.sum()), "start": str(dates[mask].min().date()),
                   "end": str(dates[mask].max().date())}
            for name, mask in (("Train", train), ("Validation", val), ("Test", test))
        },
        "models": {"Persistence": {
            "validation": errors(actual[val], last_aqi[val]),
            "test": errors(actual[test], last_aqi[test]),
        }},
    }
    all_history = []
    args.output.mkdir(parents=True, exist_ok=True)
    for name in EXPERIMENTS:
        model, history, best_epoch = train_model(name, train_data, validation, aqi_scale, args.epochs, device)
        forecast = predict(model, test_inputs, last_aqi[test], aqi_scale, device)
        prediction_table[name] = forecast
        all_history.extend(history)
        best = history[best_epoch - 1]
        summary["models"][name] = {
            "best_epoch": best_epoch, "parameters": sum(p.numel() for p in model.parameters()),
            "validation": {"mae": best["val_mae"], "rmse": best["val_rmse"]},
            "test": errors(actual[test], forecast),
        }
        if name == "Two-branch GRU":
            path = args.output / "two_branch_gru.pt"
            torch.save({
                "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                "features": FEATURES, "hours": HOURS, "days": DAYS,
                "hidden_size": HIDDEN, "hour_mean": hour_mean, "hour_scale": hour_scale,
                "day_mean": day_mean, "day_scale": day_scale, "best_epoch": best_epoch,
            }, path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            restored = ForecastGRU().to(device)
            restored.load_state_dict(checkpoint["model_state"])
            sample = tuple(branch[:BATCH_SIZE] for branch in test_inputs)
            aqi = checkpoint["day_scale"][0].item()
            np.testing.assert_allclose(predict(restored, sample, last_aqi[test][:BATCH_SIZE], aqi, device),
                                       forecast[:BATCH_SIZE], atol=1e-4)

    pd.DataFrame(all_history).to_csv(args.output / "training_history.csv", index=False)
    prediction_table.to_csv(args.output / "test_predictions.csv", index=False)
    (args.output / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, result in summary["models"].items():
        print(f"{name:17} | test MAE {result['test']['mae']:6.2f} | test RMSE {result['test']['rmse']:6.2f}")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
