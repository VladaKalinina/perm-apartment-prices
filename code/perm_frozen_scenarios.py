"""Разведочный анализ и метод замораживания для объявлений Перми.

Запуск:
python perm_frozen_scenarios.py perm_dataset.xlsx папка_результатов
Файл perm_model_experiment.py должен лежать рядом.
Дополнительная проверка с исключением подозрительных строк: --screened.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

from perm_model_experiment import load_data, partition, plt, tune_mlp

COLUMNS = {
    "ID": "listing_id", "Дата": "date", "Код рынка": "object_type",
    "Цена, ₽": "price", "Площадь, м²": "area", "Комнаты": "rooms",
    "Этаж": "level", "Этажей в доме": "levels", "Код типа дома": "building_type",
    "Широта": "geo_lat", "Долгота": "geo_lon",
}


def prepare(source, output):
    frame = pd.read_excel(source, sheet_name="Объявления").rename(columns=COLUMNS)
    frame = frame[list(COLUMNS.values())].copy()
    frame["year"] = frame["date"].dt.year
    frame["unit_price"] = frame["price"] / frame["area"]
    # Широкие пороги для проверки чувствительности, а не подтверждённые ошибки.
    flags = pd.DataFrame({
        "price_below_100k": frame["price"] < 100_000,
        "area_outside_12_to_150": ~frame["area"].between(12, 150),
        "unit_price_outside_5k_to_400k": ~frame["unit_price"].between(5_000, 400_000),
    })
    frame["flagged"] = flags.any(axis=1)
    flags.insert(0, "listing_id", frame["listing_id"])
    flags.loc[frame["flagged"]].to_csv(output / "flagged_observations.csv", index=False)
    frame[list(COLUMNS.values())].to_csv(output / "model_input.csv", index=False)
    frame.loc[~frame["flagged"], list(COLUMNS.values())].to_csv(
        output / "model_input_screened.csv", index=False
    )
    frame.isna().sum().rename("missing").to_csv(output / "missing_values.csv")
    summary = frame.groupby(["year", "object_type"]).agg(
        listings=("price", "size"), flagged=("flagged", "sum"),
        median_price=("price", "median"), median_area=("area", "median"),
        median_price_per_m2=("unit_price", "median"),
    )
    summary.to_csv(output / "data_audit.csv")
    print(summary.to_string())
    print("Всего помеченных:", int(frame["flagged"].sum()))
    return frame


def scenarios(train, valid, forecast):
    rows = []
    for market in [1, 11]:
        # Берём по одному реальному двухкомнатному профилю в каждом сегменте.
        pool = valid.loc[(valid["object_type"] == market) & (valid["rooms"] == 2)]
        pool = pool.assign(distance=(pool["area"] - pool["area"].median()).abs())
        for ref in pool.sort_values(["distance", "day"]).itertuples():
            near = train.loc[
                (train["object_type"] == market) & (train["rooms"] == ref.rooms)
                & (train["building_type"] == ref.building_type)
                & (train["levels"] == ref.levels)
                & (train["geo_lat"].sub(ref.geo_lat).abs() <= 0.012)
                & (train["geo_lon"].sub(ref.geo_lon).abs() <= 0.022)
            ]
            area_set = near.loc[near["level"] == ref.level, "area"]
            floor_set = near.loc[near["area"].sub(ref.area).abs() <= 5, "level"]
            counts = floor_set.value_counts().sort_index()
            observed_floors = counts.loc[counts >= 2].index.to_numpy()
            if len(area_set) >= 12 and len(observed_floors) >= 3 and ref.level in observed_floors:
                low, high = area_set.quantile([.10, .90])
                if high - low >= 4 and low <= ref.area <= high:
                    break
        else:
            raise ValueError(f"Недостаточно наблюдений для сценария с кодом {market}")

        base = valid.loc[[ref.Index]].copy()
        for feature, values, support in [
            ("area", np.linspace(low, high, 17), len(area_set)),
            ("level", observed_floors, len(floor_set)),
        ]:
            cases = pd.concat([base] * len(values), ignore_index=True)
            cases[feature] = values
            estimates = forecast(cases)
            for value, estimate in zip(values, estimates):
                rows.append({
                    "market_code": market, "listing_id": ref.Index,
                    "date": ref.date.date(), "rooms": ref.rooms,
                    "building_type": ref.building_type, "base_area_m2": ref.area,
                    "base_floor": ref.level, "floors": ref.levels,
                    "latitude": ref.geo_lat, "longitude": ref.geo_lon,
                    "changed_input": feature, "value": value,
                    "predicted_rub": estimate, "support_listings": support,
                })
    return pd.DataFrame(rows)


def decimal_comma(value, _):
    return f'{value:g}'.replace('.', ',')


def style_plot(ax, xlabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Цена, млн руб.')
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_formatter(FuncFormatter(decimal_comma))
    ax.xaxis.set_major_formatter(FuncFormatter(decimal_comma))
    ax.grid(axis='y', color='0.87', linewidth=0.5)
    ax.set_axisbelow(True)


def plot(scenarios, output):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.labelsize': 9.5,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'savefig.dpi': 300,
    })
    figure, axes = plt.subplots(2, 2, figsize=(6.8, 4.02))
    figure.subplots_adjust(left=.11, right=.987, top=.916, bottom=.115,
                           hspace=.79, wspace=.37)
    for row, (market, title, color) in enumerate([
        (1, 'Вторичное жилье, пятиэтажный дом', '#245889'),
        (11, 'Новостройка, 25-этажный дом', '#a34a28'),
    ]):
        y = 0.98 if row == 0 else 0.491
        figure.text(0.515, y, title, ha='center', va='top', fontsize=10,
                    fontweight='semibold')
        for ax, feature, xlabel in zip(
            axes[row], ('area', 'level'), ('Площадь, м²', 'Этаж'), strict=True,
        ):
            group = scenarios[
                scenarios.market_code.eq(market) & scenarios.changed_input.eq(feature)
            ].sort_values('value')
            marker = 'o' if feature == 'level' else None
            line = 'none' if feature == 'level' else '-'
            ax.plot(group.value, group.predicted_rub / 1e6, marker=marker,
                    linestyle=line, color=color, markersize=4.4, linewidth=1.5)
            style_plot(ax, xlabel)
            if feature == 'area':
                ax.xaxis.set_major_locator(MaxNLocator(4))
            elif market == 1:
                ax.xaxis.set_major_locator(MultipleLocator(1))
            else:
                ax.set_xticks([2, 5, 10, 15, 20, 25])
    figure.savefig(output / 'perm_frozen_scenarios.png', dpi=300, bbox_inches='tight', pad_inches=.055)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--screened", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prepare(args.dataset, args.output)
    filename = "model_input_screened.csv" if args.screened else "model_input.csv"
    data = load_data(args.output / filename)
    train, valid, _ = partition(data, "time")
    best, _ = tune_mlp(train, valid, "shared", shared=True)
    result = scenarios(train, valid, best["forecast"])
    result.to_csv(args.output / "frozen_scenarios.csv", index=False)
    plot(result, args.output)
    print(f"Архитектура: {best['widths']}. MAE валидации: {best['mae_rub']:.0f} руб.")
    print(result.groupby(["market_code", "listing_id", "changed_input"]).agg(
        input_min=("value", "min"), input_max=("value", "max"),
        prediction_first=("predicted_rub", "first"), prediction_last=("predicted_rub", "last"),
    ).round(2).to_string())


if __name__ == "__main__":
    main()
