"""Сравнение табличного трансформера с базовыми моделями на данных о квартирах в Перми."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from perm_model_experiment import CATEGORY, NUMERIC, PROTOCOLS, SEED, load_data, partition

import keras
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from perm_frozen_scenarios import prepare


MARKET_FEATURES = [*CATEGORY, "object_type"]
TOKEN_WIDTH = 32
ATTENTION_HEADS = 4
BLOCK_COUNTS = (1, 2)
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 10


def build_transformer(feature_widths, blocks):
    """Embed each original feature, then let it attend to the other features."""
    inputs = keras.Input(shape=(sum(feature_widths),), name="listing_features")
    tokens = []
    offset = 0
    for name, width in zip([*NUMERIC, *MARKET_FEATURES], feature_widths, strict=True):
        feature = inputs[:, offset:offset + width]
        tokens.append(keras.layers.Dense(TOKEN_WIDTH, name=f"token_{name}")(feature))
        offset += width
    features = keras.ops.stack(tokens, axis=1)

    for _ in range(blocks):
        normalized = keras.layers.LayerNormalization()(features)
        attention = keras.layers.MultiHeadAttention(
            num_heads=ATTENTION_HEADS, key_dim=TOKEN_WIDTH // ATTENTION_HEADS,
        )(normalized, normalized)
        features = keras.layers.Add()([features, attention])
        normalized = keras.layers.LayerNormalization()(features)
        feedforward = keras.layers.Dense(2 * TOKEN_WIDTH, activation="relu")(normalized)
        feedforward = keras.layers.Dropout(0.1)(feedforward)
        feedforward = keras.layers.Dense(TOKEN_WIDTH)(feedforward)
        features = keras.layers.Add()([features, feedforward])

    features = keras.layers.LayerNormalization()(features)
    pooled = keras.layers.GlobalAveragePooling1D()(features)
    prediction = keras.layers.Dense(1, name="log_price")(pooled)
    model = keras.Model(inputs, prediction)
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss="mae")
    return model


def predict_rubles(model, features):
    log_prices = model.predict(features, batch_size=1024, verbose=0).ravel()
    prices = np.exp(log_prices.astype(np.float64)) * 1_000_000
    if not np.isfinite(prices).all():
        raise ValueError("Non-finite predicted prices.")
    return prices


def fit_transformer(train, valid, test, protocol):
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         MARKET_FEATURES),
    ])
    x_train = transform.fit_transform(train).astype(np.float32)
    x_valid = transform.transform(valid).astype(np.float32)
    x_test = transform.transform(test).astype(np.float32)
    widths = [1] * len(NUMERIC) + [
        len(categories) for categories in transform.named_transformers_["categorical"].categories_
    ]
    y_train = np.log(train["price"].to_numpy(dtype=np.float32) / 1_000_000)
    y_valid = np.log(valid["price"].to_numpy(dtype=np.float32) / 1_000_000)

    attempts = []
    best_model = None
    best_mae = np.inf
    for blocks in BLOCK_COUNTS:
        keras.utils.set_random_seed(SEED)
        model = build_transformer(widths, blocks)
        history = model.fit(
            x_train, y_train, validation_data=(x_valid, y_valid),
            epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=PATIENCE, restore_best_weights=True,
            )],
        ).history
        valid_mae = np.abs(predict_rubles(model, x_valid) - valid["price"].to_numpy()).mean()
        attempts.append({
            "protocol": protocol, "blocks": blocks, "token_width": TOKEN_WIDTH,
            "heads": ATTENTION_HEADS, "epochs_run": len(history["val_loss"]),
            "best_epoch": int(np.argmin(history["val_loss"])) + 1,
            "val_mae_rub": valid_mae, "parameters": model.count_params(),
        })
        print(f"{protocol}: {blocks} block(s), validation MAE {valid_mae:,.2f} RUB",
              flush=True)
        if valid_mae < best_mae:
            best_model, best_mae = model, valid_mae

    winner = min(attempts, key=lambda attempt: attempt["val_mae_rub"])
    for attempt in attempts:
        attempt["selected"] = attempt is winner
    return predict_rubles(best_model, x_test), attempts


def validate_reference(test, path):
    columns = ["listing_id", "date", "object_type", "location", "price"]
    reference = pd.read_csv(path, usecols=columns, parse_dates=["date"])
    pd.testing.assert_frame_equal(
        test.reset_index()[columns], reference[columns], check_dtype=False,
    )


def describe_errors(predictions, protocol):
    rows = []
    for group, sample in [("all", predictions), *predictions.groupby("object_type")]:
        error = sample["transformer"] - sample["price"]
        rows.append({
            "protocol": protocol, "group": group, "model": "tabular_transformer",
            "rows": len(sample), "mae_rub": error.abs().mean(),
            "rmse_rub": np.sqrt(error.pow(2).mean()), "bias_rub": error.mean(),
            "location_mae_rub": error.abs().groupby(sample["location"]).mean().mean(),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="The original perm_dataset.xlsx")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-dir", type=Path,
                        help="Original Keras results for checking identical test rows")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as temp:
        prepared = Path(temp)
        prepare(args.dataset, prepared)
        data = load_data(prepared / "model_input_screened.csv")

    metrics = []
    attempts = []
    for protocol in PROTOCOLS:
        train, valid, test = partition(data, protocol)
        if args.reference_dir is not None:
            validate_reference(test, args.reference_dir / f"predictions_{protocol}.csv")
        print(f"{protocol}: train={len(train)}, validation={len(valid)}, test={len(test)}",
              flush=True)
        predicted, protocol_attempts = fit_transformer(train, valid, test, protocol)
        predictions = test[["date", "object_type", "location", "price"]].assign(
            transformer=predicted,
        )
        predictions.to_csv(args.output / f"predictions_transformer_{protocol}.csv")
        metrics.extend(describe_errors(predictions, protocol))
        attempts.extend(protocol_attempts)

    pd.DataFrame(metrics).to_csv(args.output / "transformer_metrics.csv", index=False)
    pd.DataFrame(attempts).to_csv(args.output / "transformer_validation.csv", index=False)


if __name__ == "__main__":
    main()
