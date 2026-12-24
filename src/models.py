"""Hai mô hình baseline. Mỗi hàm nhận data train và valid, trả về điểm rủi ro cho valid."""
import lightgbm as lgb
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def predict_logistic(X_train, y_train, X_valid, seed):
    """Logistic regression: mốc đơn giản nhất để so sánh."""
    num_cols = [c for c in X_train.columns if is_numeric_dtype(X_train[c])]
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    # Mô hình này không nhận ô trống và chữ, nên phải điền ô trống và đổi chữ thành số
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    # Pipeline chỉ học trung vị, độ lệch chuẩn... từ X_train, không nhìn vào X_valid
    model = make_pipeline(prepare, LogisticRegression(max_iter=1000, random_state=seed))
    model.fit(X_train, y_train)
    return model.predict_proba(X_valid)[:, 1], None


LGBM_PARAMS = {
    "objective": "binary",
    "n_estimators": 5000,        # chỉ là mức trần, early stopping sẽ dừng sớm hơn
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_lambda": 1.0,
    "n_jobs": -1,
    "verbose": -1,
}


def predict_lgbm(X_train, y_train, X_valid, seed, params=LGBM_PARAMS):
    """LightGBM: tự xử lý ô trống và cột kiểu category."""
    # Tách 10% của phần train để quyết định lúc dừng.
    # Nếu dùng chính X_valid để dừng thì AUC đo được sẽ cao hơn thực tế một chút.
    X_fit, X_stop, y_fit, y_stop = train_test_split(
        X_train, y_train, test_size=0.1, stratify=y_train, random_state=seed)

    model = lgb.LGBMClassifier(**params, random_state=seed)
    model.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    return model.predict_proba(X_valid)[:, 1], model


MODELS = {"logistic": predict_logistic, "lgbm": predict_lgbm}
