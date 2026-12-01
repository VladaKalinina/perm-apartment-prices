"""Проверка выгрузок Нейросимулятора 5 и воспроизведение рисунка 2."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_metrics(predictions_path):
    baseline = pd.read_csv(predictions_path)
    if "protocol" in baseline:
        baseline = baseline.loc[baseline["protocol"].eq("time")].reset_index(drop=True)

    exported = pd.read_excel(ROOT / "neurosimulator/output/test_predictions.xlsx")
    test = pd.read_excel(ROOT / "neurosimulator/input/test.xlsx", header=None)
    inputs = [f"X{i}" for i in range(1, 17)] + ["D1"]
    np.testing.assert_allclose(exported[inputs].to_numpy(), test.to_numpy(), atol=1e-12)
    price = baseline["price"].to_numpy()
    np.testing.assert_allclose(np.exp(exported["D1"]) * 1e6, price, atol=1e-6)
    error = np.exp(exported["Y1"]) * 1e6 - price
    squared_error = error.pow(2)
    return pd.DataFrame([{
        "model": "neurosimulator",
        "rows": len(price),
        "mae_rub": error.abs().mean(),
        "location_mae_rub": error.abs().groupby(baseline["location"]).mean().mean(),
        "rmse_rub": np.sqrt(squared_error.mean()),
        "bias_rub": error.mean(),
    }])


def area_forecast(scenarios_path):
    cases = pd.read_csv(scenarios_path)
    area = cases.loc[
        cases["listing_id"].eq(30939) & cases["changed_input"].eq("area"),
        ["value", "predicted_rub"],
    ].reset_index(drop=True)
    exported = pd.read_csv(ROOT / "neurosimulator/output/forecast_area_y1.csv")
    np.testing.assert_array_equal(exported["scenario_row"], np.arange(1, len(area) + 1))
    return area.rename(columns={"value": "area_m2", "predicted_rub": "keras_rub"}).assign(
        neurosimulator_rub=np.exp(exported["y1_log_million_rub"]) * 1e6
    )


def draw_area_forecast(area, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })
    figure, ax = plt.subplots(figsize=(6.15, 2.32))
    ax.plot(area["area_m2"], area["keras_rub"] / 1e6, color="#245889",
            linewidth=1.6, label="Персептрон Keras")
    ax.plot(area["area_m2"], area["neurosimulator_rub"] / 1e6, color="#a34a28",
            linewidth=1.6, linestyle="--", label="«Нейросимулятор 5»")
    ax.set(xlabel="Площадь, м²", ylabel="Цена, млн руб.")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    ax.grid(axis="y", color="0.87", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    figure.tight_layout(pad=.6)
    figure.savefig(output, dpi=300, bbox_inches="tight", pad_inches=.05)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predictions", type=Path, default=ROOT / "results/predictions.csv")
    parser.add_argument("--scenarios", type=Path, default=ROOT / "results/frozen_scenarios.csv")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = test_metrics(args.predictions)
    metrics.to_csv(args.output / "neurosimulator_test_metrics.csv", index=False)
    area = area_forecast(args.scenarios)
    area.to_csv(args.output / "neurosimulator_area_forecasts.csv", index=False)
    draw_area_forecast(area, args.output / "neurosimulator_area_forecast.png")
    print(metrics.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
