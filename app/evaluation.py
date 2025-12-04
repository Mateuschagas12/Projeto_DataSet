import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def evaluate_models(X, y, models):

    # Identificando colunas numéricas e categóricas
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
    categorical_features = X.select_dtypes(include=["object"]).columns

    # Preprocessamento: normaliza numéricas, faz OneHot nas categóricas
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    results = []

    for model_name, (model, params) in models.items():
        print(f"\n🔎 Treinando modelo: {model_name}...")

        pipeline = Pipeline([
            ("preprocess", preprocess),
            ("classifier", model)
        ])

        grid = GridSearchCV(
            pipeline,
            params,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            return_train_score=False
        )

        grid.fit(X, y)
        best = grid.best_estimator_

        print(f"✔ Melhor configuração: {grid.best_params_}")

        acc_list, prec_list, rec_list, f1_list = [], [], [], []

        for train_idx, test_idx in cv.split(X, y):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            best.fit(X_train, y_train)
            pred = best.predict(X_test)

            acc_list.append(accuracy_score(y_test, pred))
            prec_list.append(precision_score(y_test, pred))
            rec_list.append(recall_score(y_test, pred))
            f1_list.append(f1_score(y_test, pred))

        results.append({
            "Modelo": model_name,
            "Melhor Parâmetros": grid.best_params_,
            "Accuracy Média": np.mean(acc_list),
            "Accuracy Desvio": np.std(acc_list),
            "Precision Média": np.mean(prec_list),
            "Precision Desvio": np.std(prec_list),
            "Recall Média": np.mean(rec_list),
            "Recall Desvio": np.std(rec_list),
            "F1 Média": np.mean(f1_list),
            "F1 Desvio": np.std(f1_list),
        })

    return pd.DataFrame(results)
