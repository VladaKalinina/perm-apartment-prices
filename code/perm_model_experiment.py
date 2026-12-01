"""Эксперимент с ценами объявлений Перми.

Зависимости: pandas, numpy, matplotlib, scikit-learn, keras и jax[cpu].
Запуск: python perm_model_experiment.py perm_listing_candidates.csv results
"""
import argparse
import hashlib
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
NUMERIC = ["area", "level", "levels", "geo_lat", "geo_lon", "day"]
CATEGORY = ["rooms", "building_type"]
ARCHITECTURES = [(24,), (48, 24)]
MODELS = {"analog": "Аналоги", "shared": "Общая MLP", "separate": "Две MLP"}
PROTOCOLS = {"time": "По времени", "unseen": "Новые локации"}


def load_data(path):
    data = pd.read_csv(path, parse_dates=["date"]).set_index("listing_id")
    data = data.loc[data["object_type"].isin([1, 11])].copy()
    data["day"] = (data["date"] - pd.Timestamp("2018-01-01")).dt.days
    data["location"] = data["geo_lat"].map("{:.3f}".format) + "," + data["geo_lon"].map("{:.3f}".format)
    return data


def partition(data, protocol):
    if protocol == "unseen":
        # Фиксируем отложенные ячейки по координатам без учёта цен.
        held = data["location"].map(
            lambda key: int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 10 < 3
        )
    else:
        held = pd.Series(False, index=data.index)
    train = data.loc[(data["date"] < "2020-09-01") & ~held]
    valid = data.loc[data["date"].between("2020-09-01", "2020-12-31") & ~held]
    test = data.loc[data["date"] >= "2021-01-01"]
    if protocol == "unseen":
        test = test.loc[held]
        assert set(test["location"]).isdisjoint(set(train["location"]) | set(valid["location"]))
    assert train["date"].max() < valid["date"].min() < test["date"].min()
    return train, valid, test


def analog_forecast(train, examples, neighbors):
    prices = pd.Series(index=examples.index, dtype=float)
    columns = ["geo_lat", "geo_lon", "area", "day"]
    for (market, rooms), sample in examples.groupby(["object_type", "rooms"]):
        pool = train.loc[(train["object_type"] == market) & (train["rooms"] == rooms)]
        scale = StandardScaler().fit(pool[columns])
        nearest = NearestNeighbors(n_neighbors=neighbors).fit(scale.transform(pool[columns]))
        matches = nearest.kneighbors(scale.transform(sample[columns]), return_distance=False)
        unit_price = (pool["price"] / pool["area"]).to_numpy()
        prices.loc[sample.index] = np.median(unit_price[matches], axis=1) * sample["area"]
    return prices


def fit_mlp(train, valid, widths, shared):
    keras.utils.set_random_seed(SEED)
    categories = [*CATEGORY, "object_type"] if shared else CATEGORY
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    ])
    x_train = transform.fit_transform(train).astype("float32")
    x_valid = transform.transform(valid).astype("float32")
    y_train = np.log(train["price"].to_numpy(dtype="float32") / 1_000_000)
    y_valid = np.log(valid["price"].to_numpy(dtype="float32") / 1_000_000)
    model = keras.Sequential([
        keras.Input(shape=(x_train.shape[1],)),
        *[keras.layers.Dense(width, activation="relu") for width in widths],
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss="mae")
    history = model.fit(
        x_train, y_train,
        validation_data=(x_valid, y_valid),
        epochs=100, batch_size=256, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)],
    )

    def forecast(examples):
        inputs = transform.transform(examples).astype("float32")
        log_price = model.predict(inputs, batch_size=1024, verbose=0).ravel()
        return pd.Series(np.exp(log_price).astype(float) * 1_000_000, index=examples.index)

    return forecast, history.history


def tune_mlp(train, valid, label, shared):
    attempts = []
    for widths in ARCHITECTURES:
        forecast, history = fit_mlp(train, valid, widths, shared)
        mae = (forecast(valid) - valid["price"]).abs().mean()
        attempts.append(dict(
            label=label, widths=" → ".join(map(str, widths)), mae_rub=mae,
            forecast=forecast, history=history,
        ))
    return min(attempts, key=lambda row: row["mae_rub"]), attempts


def describe_errors(results, protocol):
    rows = []
    scopes = [("Все", results), *list(results.groupby("object_type"))]
    for label, scope in scopes:
        for name in MODELS:
            residual = scope[name] - scope["price"]
            rows.append(dict(
                protocol=protocol, group=str(label), model=name, rows=len(scope),
                mae_rub=residual.abs().mean(), rmse_rub=np.sqrt(residual.pow(2).mean()),
                bias_rub=residual.mean(),
                location_mae_rub=residual.abs().groupby(scope["location"]).mean().mean(),
            ))
    return rows


def permutation_importance(forecast, test):
    groups = {"Координаты": ["geo_lat", "geo_lon"], "Площадь": ["area"],
              "Этаж и этажность": ["level", "levels"], "Дата": ["day"],
              "Тип рынка": ["object_type"], "Комнатность": ["rooms"],
              "Тип дома": ["building_type"]}
    rng = np.random.default_rng(SEED)
    reference = (forecast(test) - test["price"]).abs().mean()
    rows = []
    for label, columns in groups.items():
        deltas = []
        for _ in range(5):
            altered = test.copy()
            altered[columns] = test[columns].to_numpy()[rng.permutation(len(test))]
            deltas.append((forecast(altered) - test["price"]).abs().mean() - reference)
        rows.append({"feature": label, "mean_delta_mae_rub": np.mean(deltas),
                     "std_delta_mae_rub": np.std(deltas, ddof=1)})
    return pd.DataFrame(rows).sort_values("mean_delta_mae_rub", ascending=False)


def plot_results(output, results, winners, importance):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
    colors = {1: "#265a87", 11: "#b75731"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for col, key in enumerate(["time", "unseen"]):
        data = results[key]
        for market, group in data.groupby("object_type"):
            actual = group["price"] / 1e6
            forecast = group["shared"] / 1e6
            axes[0, col].scatter(actual, forecast, s=9, alpha=.32, color=colors[market], label=f"Код {market}")
            axes[1, col].scatter(forecast, forecast - actual, s=9, alpha=.32, color=colors[market])
        low = min(data["price"].min(), data["shared"].min()) / 1e6
        high = max(data["price"].max(), data["shared"].max()) / 1e6
        axes[0, col].plot([low, high], [low, high], "--", color="#515760", linewidth=1)
        axes[0, col].set(title=PROTOCOLS[key], xlabel="Цена объявления, млн ₽", ylabel="Прогноз, млн ₽")
        axes[0, col].legend()
        axes[1, col].axhline(0, color="#515760", linestyle="--", linewidth=1)
        axes[1, col].set(xlabel="Прогноз, млн ₽", ylabel="Прогноз − цена, млн ₽")
    fig.suptitle("Тестовая выборка. Общая нейросеть")
    fig.savefig(output / "perm_diagnostics.png", dpi=160)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    ax = axs[0]
    for key, name in [("loss", "Обучение"), ("val_loss", "Валидация")]:
        values = winners["time"][key]
        ax.plot(range(1, len(values) + 1), values, label=name)
    ax.set(xlabel="Эпоха", ylabel="MAE логарифма цены", title="Общая MLP. Разбиение по времени")
    ax.legend()
    ordered = importance.sort_values("mean_delta_mae_rub")
    axs[1].barh(ordered["feature"], ordered["mean_delta_mae_rub"] / 1000,
                xerr=ordered["std_delta_mae_rub"] / 1000, color="#265a87")
    axs[1].set(xlabel="Изменение MAE, тыс. ₽", title="Перестановочная важность. Тест по времени")
    axs[1].axvline(0, color="#515760", linewidth=1)
    fig.savefig(output / "perm_training_importance.png", dpi=160)
    plt.close(fig)


def run(source, output):
    data = load_data(source)
    output.mkdir(parents=True, exist_ok=True)
    all_metrics, all_attempts, results, winners = [], [], {}, {}
    for protocol in PROTOCOLS:
        train, valid, test = partition(data, protocol)
        print(protocol, len(train), len(valid), len(test),
              test.groupby("object_type").size().to_dict(), flush=True)
        analog_options = [(k, (analog_forecast(train, valid, k) - valid["price"]).abs().mean())
                          for k in [10, 25, 50]]
        k, _ = min(analog_options, key=lambda row: row[1])
        all_attempts.extend(dict(protocol=protocol, label="analog", parameter=str(size),
                                 mae_rub=mae, selected=size == k) for size, mae in analog_options)

        shared, attempts = tune_mlp(train, valid, "shared", shared=True)
        groups = {}
        for market in [1, 11]:
            subset = train.loc[train["object_type"] == market]
            validation = valid.loc[valid["object_type"] == market]
            groups[market], group_attempts = tune_mlp(subset, validation, str(market), shared=False)
            attempts.extend(group_attempts)
        chosen = [shared, *groups.values()]
        all_attempts.extend(dict(protocol=protocol, label=row["label"], parameter=row["widths"],
                                 mae_rub=row["mae_rub"], selected=any(row is x for x in chosen))
                            for row in attempts)
        print(pd.DataFrame(all_attempts).query("protocol == @protocol").to_string(index=False), flush=True)

        result = test[["date", "object_type", "location", "price"]].copy()
        result["analog"] = analog_forecast(train, test, k)
        result["shared"] = shared["forecast"](test)
        result["separate"] = pd.concat([
            groups[market]["forecast"](test.loc[test["object_type"] == market])
            for market in groups
        ])
        for key in MODELS:
            result[f"{key}_error"] = result[key] - result["price"]
            result[f"{key}_abs"] = result[f"{key}_error"].abs()
        assert result[list(MODELS)].notna().all().all()
        result.to_csv(output / f"predictions_{protocol}.csv")
        all_metrics.extend(describe_errors(result, protocol))
        results[protocol] = result
        winners[protocol] = shared["history"]
        if protocol == "time":
            importance = permutation_importance(shared["forecast"], test)
            importance.to_csv(output / "importance.csv", index=False)

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(all_attempts).to_csv(output / "attempts.csv", index=False)
    pd.DataFrame(winners["time"]).to_csv(output / "learning_curve.csv", index_label="epoch0")
    plot_results(output, results, winners, importance)
    print(metrics.round(1).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
