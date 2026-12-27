"""Part D: churn model, leakage check, model comparison and an outreach threshold chosen in rupees.

Usage: python part_d_model.py
Reads outputs/subscriber_features.csv in its file order and writes every Part D file into outputs/.
"""
import json

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]  # both are recorded while the subscriber cancels
LEAK_LIMIT = 0.90

CONTACT_COST_INR = 500
RETAINED_SHARE = 0.35
RETAINED_VALUE_INR = 4800
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]  # 0.10, 0.15, ..., 0.70


def load_features():
    """Read the feature table; an empty ticket count means the subscriber raised no ticket."""
    df = pd.read_csv("outputs/subscriber_features.csv")
    counts = ["tickets_90d", "high_priority_tickets"]
    df[counts] = df[counts].fillna(0)
    return df


def leak_columns(df):
    """Return the two suspicious columns as numbers (the text column becomes 'is not empty')."""
    return pd.DataFrame({"retention_offer_declined": df["retention_offer_declined"],
                         "cancellation_reason": df["cancellation_reason"].notna().astype(int)})


def encode(df):
    """Turn the 11 clean candidate columns into 12 numeric ones."""
    return pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)


def pipeline(model):
    """Impute, scale, then model. Inside a pipeline all three learn from training rows only."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def logistic(**options):
    """The logistic regression used throughout this Part."""
    return LogisticRegression(max_iter=1000, random_state=SEED, **options)


def folds():
    """Five stratified folds: every fold keeps the 13.9% churn share."""
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def split(X, y):
    """The one fixed 80/20 split."""
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def write_json(name, data):
    """Write a dictionary to outputs/<name>.json and print it."""
    with open("outputs/%s.json" % name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print("\n%s\n%s" % (name, json.dumps(data, indent=2)))


def write_csv(name, table):
    """Write a table to outputs/<name>.csv and print its first rows."""
    table.to_csv("outputs/%s.csv" % name, index=False)
    print("\n%s\n%s" % (name, table.head(20).to_string(index=False)))


def baseline(y_train, y_test):
    """Task 1: split sizes, and the lazy model that says nobody ever leaves."""
    lazy = [0] * len(y_test)
    return {"train_rows": len(y_train), "test_rows": len(y_test), "train_churners": int(y_train.sum()),
            "test_churners": int(y_test.sum()), "lazy_accuracy": round(accuracy_score(y_test, lazy), 4),
            "lazy_recall": recall_score(y_test, lazy)}


def leakage_scan(df):
    """Task 2: how well does each single column predict churn on its own? Near 1.0 is suspicious."""
    columns = pd.concat([df[NUMERIC], leak_columns(df)], axis=1)
    columns["avg_resolution_hours"] = columns["avg_resolution_hours"].fillna(columns["avg_resolution_hours"].median())
    rows = []
    for name in columns:
        auc = roc_auc_score(df["churned"], columns[name])
        auc = max(auc, 1 - auc)  # a feature that predicts in reverse is just as informative
        rows.append((name, round(auc, 4), str(auc >= LEAK_LIMIT).lower()))
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def leakage_models(df, X, y):
    """Task 2: the same model with and without the two leaks."""
    rows = []
    for variant, data in [("clean", X), ("with_leaks", pd.concat([X, leak_columns(df)], axis=1))]:
        X_train, X_test, y_train, y_test = split(data, y)
        model = pipeline(logistic()).fit(X_train, y_train)
        size = pd.Series(abs(model[-1].coef_[0]), index=data.columns).sort_values(ascending=False)
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        rows.append((variant, auc, size.iloc[0], size.iloc[1:].median()))
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                       "median_abs_other_coefficients"]).round(4)


def candidate_models():
    """Task 3: the sixteen models of the brief."""
    models = {"lr": logistic()}
    for k in (3, 5, 7, 9, 11):
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for rate in (0.1, 0.5):
        models["gb_lr%s" % rate] = GradientBoostingClassifier(learning_rate=rate, max_depth=3, n_estimators=100,
                                                              random_state=SEED)
    return models


def compare_models(X_train, y_train):
    """Task 3: five-fold cross-validation of every model on the training rows."""
    rows = []
    for name, model in candidate_models().items():
        cv = pd.DataFrame(cross_validate(pipeline(model), X_train, y_train, cv=folds(), return_train_score=True,
                                         scoring=["f1", "roc_auc", "accuracy"]))
        mean, std = cv.mean(), cv.std(ddof=1)
        rows.append({
            "model": name, "cv_f1_mean": mean["test_f1"], "cv_f1_std": std["test_f1"],
            "cv_auc_mean": mean["test_roc_auc"], "cv_auc_std": std["test_roc_auc"],
            "cv_auc_low": mean["test_roc_auc"] - 2 * std["test_roc_auc"],
            "cv_auc_high": mean["test_roc_auc"] + 2 * std["test_roc_auc"],
            "cv_accuracy_mean": mean["test_accuracy"], "train_accuracy_mean": mean["train_accuracy"],
            "fit_seconds_mean": mean["fit_time"]})
    return pd.DataFrame(rows).round(4)


def compare_imbalance(X_train, X_test, y_train, y_test):
    """Task 4: no correction, class weights and SMOTE. Return (table, training rows after SMOTE)."""
    prepare = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)
    train, test = prepare.transform(X_train), prepare.transform(X_test)
    # Only training rows are resampled; the test rows must keep the real churn share.
    smote_X, smote_y = SMOTE(random_state=SEED).fit_resample(train, y_train)
    fitted = {
        "none": logistic().fit(train, y_train),
        "class_weight_balanced": logistic(class_weight="balanced").fit(train, y_train),
        "smote": logistic().fit(smote_X, smote_y),
    }
    rows = []
    for name, model in fitted.items():
        predicted = model.predict(test)
        rows.append((name, accuracy_score(y_test, predicted), precision_score(y_test, predicted),
                     recall_score(y_test, predicted), f1_score(y_test, predicted),
                     roc_auc_score(y_test, model.predict_proba(test)[:, 1])))
    table = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4)
    return table, smote_y


def net_value(tp, fp, contact_cost):
    """Rupees gained from retained churners minus the cost of contacting everyone above the threshold."""
    return tp * RETAINED_SHARE * RETAINED_VALUE_INR - (tp + fp) * contact_cost


def threshold_table(y_test, probability):
    """Task 5: outcomes and rupees at each of the 13 thresholds."""
    rows = []
    for threshold in THRESHOLDS:
        contacted = probability >= threshold
        tp = int((contacted & (y_test == 1)).sum())
        fp = int((contacted & (y_test == 0)).sum())
        rows.append((threshold, tp, fp, int(y_test.sum()) - tp, precision_score(y_test, contacted),
                     recall_score(y_test, contacted), f1_score(y_test, contacted),
                     net_value(tp, fp, CONTACT_COST_INR)))
    return pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1",
                                       "net_value_inr"]).round(4)


def choose_threshold(table):
    """Task 5: the best threshold by rupees and, for comparison, by F1 (idxmax keeps the lower on a tie)."""
    by_value = table.loc[table["net_value_inr"].idxmax()]
    by_f1 = table.loc[table["f1"].idxmax()]
    return {"threshold": float(by_value["threshold"]), "net_value_inr": round(float(by_value["net_value_inr"]), 2),
            "f1_optimal_threshold": float(by_f1["threshold"]),
            "net_value_at_f1_optimal_inr": round(float(by_f1["net_value_inr"]), 2)}


def score_everyone(df, X, y, threshold):
    """Task 6: score each subscriber with a model that never saw them. Return (scores, summary)."""
    probability = cross_val_predict(pipeline(logistic()), X, y, cv=folds(), method="predict_proba")[:, 1]
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": probability.round(4)})
    scores["risk_band"] = "Low"
    scores.loc[scores["churn_probability"] >= threshold / 2, "risk_band"] = "Medium"
    scores.loc[scores["churn_probability"] >= threshold, "risk_band"] = "High"
    churn_by_band = y.groupby(scores["risk_band"])
    bands = ["High", "Medium", "Low"]
    summary = {"oof_roc_auc": round(roc_auc_score(y, probability), 4), "threshold": threshold,
               "rows_per_band": {b: int(churn_by_band.size()[b]) for b in bands},
               "churn_rate_per_band": {b: round(float(churn_by_band.mean()[b]), 4) for b in bands}}
    return scores, summary


def main():
    """Run the six tasks in order."""
    df = load_features()
    X, y = encode(df), df["churned"]
    X_train, X_test, y_train, y_test = split(X, y)

    write_csv("leakage_scan", leakage_scan(df))
    write_csv("leakage_model_comparison", leakage_models(df, X, y))
    write_csv("model_comparison", compare_models(X_train, y_train))

    imbalance, smote_y = compare_imbalance(X_train, X_test, y_train, y_test)
    write_csv("imbalance_comparison", imbalance)
    write_json("split_and_baseline", {**baseline(y_train, y_test), "smote_train_rows": len(smote_y),
                                      "smote_train_churners": int(smote_y.sum())})

    model = pipeline(logistic()).fit(X_train, y_train)
    table = threshold_table(y_test, model.predict_proba(X_test)[:, 1])
    write_csv("threshold_table", table)
    chosen = choose_threshold(table)
    write_json("chosen_threshold", chosen)
    # README answer D-4: the same 13 thresholds if a contact cost twice as much.
    doubled = net_value(table["tp"], table["fp"], 2 * CONTACT_COST_INR)
    write_csv("threshold_double_cost", pd.DataFrame({"threshold": table["threshold"], "net_value_inr": doubled}))

    write_csv("lr_coefficients", pd.DataFrame({"feature": X.columns, "coefficient": model[-1].coef_[0].round(4)}))
    scores, summary = score_everyone(df, X, y, chosen["threshold"])
    write_csv("churn_scores", scores)
    write_json("churn_scores_summary", summary)


if __name__ == "__main__":
    main()
