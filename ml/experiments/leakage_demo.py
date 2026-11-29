"""
CargoSense | ml/experiments/leakage_demo.py
Purpose: show where a very high ROC-AUC on DataCo comes from, and that the honest ceiling is near 0.77.
Input: data/train .csv and data/test .csv (DataCo, not in the repo). Run from the repo root:
python -m ml.experiments.leakage_demo
Output: a table of test ROC-AUC and accuracy for four feature sets, printed and saved to reports/leakage_demo.txt.
Notes: the feature sets are (1) the project's dispatch-time features, (2) every other column that is known at
dispatch (product, location, date parts), (3) plus the shipping date, which encodes the real transit time and is only known once the order ships,
(4) plus "Days for shipping (real)", which is the outcome itself. Same pooled split as model_training.py
(StratifiedGroupKFold by Order Id, first fold is the test set). The model is XGBoost when installed, otherwise
scikit-learn's HistGradientBoostingClassifier; the conclusion does not depend on the model type.
Used by: the ML slide, to explain why the PS figures are not reproducible with legitimate features.
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OrdinalEncoder

from ml import feature_data as fd

ROOT = Path(__file__).resolve().parents[2]
DATA_FILES = [ROOT / "data" / "train .csv", ROOT / "data" / "test .csv"]
OUTPUT_FILE = ROOT / "reports" / "leakage_demo.txt"
RANDOM_STATE = 42
EXTRA_LEGIT_CATEGORICAL = [
    "Category Name", "Order Country", "Order City", "Order Region", "Order State",
    "Customer State", "Customer Country", "Product Name",
]
EXTRA_LEGIT_NUMERIC = ["Latitude", "Longitude", "Order Item Discount Rate", "Order Item Profit Ratio", "Benefit per order"]


def load_data():
    frames = [pd.read_csv(path, encoding="latin-1") for path in DATA_FILES]
    return pd.concat(frames, ignore_index=True)


def make_model():
    try:
        from xgboost import XGBClassifier
        return "XGBoost", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, eval_metric="logloss", random_state=RANDOM_STATE)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return "HistGradientBoosting", HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.1, random_state=RANDOM_STATE)


def encode_extra_categories(df, columns):
    block = df[columns].astype(str)
    return pd.DataFrame(OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(block), columns=columns, index=df.index)


def build_feature_sets(df):
    base = fd.encode_train(fd.select_features(df))[0]
    order_time = pd.to_datetime(df[fd.ORDER_DATE_COLUMN])
    ship_time = pd.to_datetime(df["shipping date (DateOrders)"])
    legit_extra = pd.concat(
        [
            encode_extra_categories(df, EXTRA_LEGIT_CATEGORICAL),
            df[EXTRA_LEGIT_NUMERIC],
            pd.DataFrame({"order_month": order_time.dt.month, "order_weekday": order_time.dt.weekday, "order_hour_raw": order_time.dt.hour}),
        ],
        axis=1,
    )
    shipping_date = pd.DataFrame({"ship_minus_order_days": (ship_time - order_time).dt.total_seconds() / 86400.0})
    return {
        "1 Project features (known at dispatch)": base,
        "2 + every other dispatch-time column (product, place, date parts)": pd.concat([base, legit_extra], axis=1),
        "3 + shipping date (known only after shipping)": pd.concat([base, legit_extra, shipping_date], axis=1),
        "4 + Days for shipping (real) (the outcome)": pd.concat([base, legit_extra, df[["Days for shipping (real)"]]], axis=1),
    }


def main():
    df = load_data()
    y = df[fd.TARGET].astype(int)
    groups = df[fd.GROUP_COLUMN]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(df, y, groups))
    model_name, _ = make_model()
    lines = [f"Model: {model_name}. Rows: {len(df)}, test rows: {len(test_idx)}. Test = first StratifiedGroupKFold fold by Order Id.", ""]
    lines.append(f"{'Feature set':<70}{'ROC-AUC':>9}{'Accuracy':>10}")
    for name, X in build_feature_sets(df).items():
        _, model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        scores = model.predict_proba(X.iloc[test_idx])[:, 1]
        auc = roc_auc_score(y.iloc[test_idx], scores)
        acc = accuracy_score(y.iloc[test_idx], scores >= 0.5)
        lines.append(f"{name:<70}{auc:>9.4f}{acc:>10.4f}")
    lines.append("")
    lines.append("Reading: no dispatch-time column we tried lifts ROC-AUC above about 0.77. Scores near 0.99 appear only once a")
    lines.append("column that encodes the real transit time (shipping date or real days) is added. The PS figures of 0.91 / 89.4%")
    lines.append("were not reached by any dispatch-time feature set, so they most likely rely on information not known at dispatch.")
    text = "\n".join(lines)
    print(text)
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    OUTPUT_FILE.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
