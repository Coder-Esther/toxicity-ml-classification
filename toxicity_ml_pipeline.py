import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier


def split_features_target(df):
    work_df = df.copy()
    y_vals = work_df['Class']
    if y_vals.dtype == object:
        y_vals = y_vals.astype(str).str.strip()
        unique_vals = sorted(y_vals.unique().tolist())
        if len(unique_vals) != 2:
            raise ValueError('Class column must contain exactly two classes')
        y_vals = y_vals.map({unique_vals[0]: 0, unique_vals[1]: 1})
    X_vals = work_df.drop(columns = ['Class'])
    return X_vals, y_vals


def build_preprocessor(X_vals):
    numeric_cols = X_vals.select_dtypes(include = ['number']).columns.tolist()
    categorical_cols = [col_name for col_name in X_vals.columns if col_name not in numeric_cols]
    transformer_obj = ColumnTransformer(transformers = [
        ('num', SimpleImputer(strategy = 'median'), numeric_cols),
        ('cat', Pipeline(steps = [('imputer', SimpleImputer(strategy = 'most_frequent')), ('onehot', OneHotEncoder(handle_unknown = 'ignore'))]), categorical_cols)
    ])
    return transformer_obj


def get_model_grid():
    return {
        'Random Forest': (RandomForestClassifier(random_state = 42, class_weight = 'balanced', n_jobs = -1), {'selector__k': [10, 20, 30, 'all'], 'model__n_estimators': [200, 500], 'model__max_depth': [None, 6, 10]}),
        'Gradient Boosting': (GradientBoostingClassifier(random_state = 42), {'selector__k': [10, 20, 30, 'all'], 'model__n_estimators': [100, 300], 'model__learning_rate': [0.03, 0.05, 0.1], 'model__max_depth': [2, 3]}),
        'XGBoost': (XGBClassifier(random_state = 42, eval_metric = 'logloss', n_jobs = -1), {'selector__k': [10, 20, 30, 'all'], 'model__n_estimators': [200, 300], 'model__max_depth': [3, 4, 6], 'model__learning_rate': [0.03, 0.05, 0.1], 'model__subsample': [0.8, 0.9], 'model__colsample_bytree': [0.8, 0.9]}),
        'AdaBoost': (AdaBoostClassifier(random_state = 42), {'selector__k': [10, 20, 30, 'all'], 'model__n_estimators': [100, 300, 500], 'model__learning_rate': [0.03, 0.05, 0.1, 0.5]}),
        'Extra Trees': (ExtraTreesClassifier(random_state = 42, class_weight = 'balanced', n_jobs = -1), {'selector__k': [10, 20, 30, 'all'], 'model__n_estimators': [200, 500], 'model__max_depth': [None, 6, 10]})
    }


def run_nested_cv(df):
    X_vals, y_vals = split_features_target(df)
    prep_obj = build_preprocessor(X_vals)
    outer_cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)
    inner_cv = StratifiedKFold(n_splits = 3, shuffle = True, random_state = 42)
    scoring = {'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall', 'f1': 'f1', 'roc_auc': 'roc_auc'}
    result_rows = []
    model_grid = get_model_grid()
    for model_name in tqdm(model_grid):
        model_obj, param_grid = model_grid[model_name]
        pipe_obj = Pipeline(steps = [('prep', prep_obj), ('selector', SelectKBest(score_func = mutual_info_classif, k = 20)), ('model', model_obj)])
        search_obj = GridSearchCV(estimator = pipe_obj, param_grid = param_grid, scoring = 'f1', cv = inner_cv, n_jobs = -1)
        cv_obj = cross_validate(search_obj, X_vals, y_vals, cv = outer_cv, scoring = scoring, n_jobs = 1)
        result_rows.append({'Model': model_name, 'Accuracy': np.mean(cv_obj['test_accuracy']), 'Precision': np.mean(cv_obj['test_precision']), 'Recall': np.mean(cv_obj['test_recall']), 'F1-score': np.mean(cv_obj['test_f1']), 'ROC-AUC': np.mean(cv_obj['test_roc_auc'])})
    results_df = pd.DataFrame(result_rows).sort_values(by = ['F1-score', 'ROC-AUC'], ascending = False).reset_index(drop = True)
    return results_df


def main():
    df = pd.read_csv('data.csv')
    results_df = run_nested_cv(df)
    print(results_df.head())


if __name__ == '__main__':
    main()
