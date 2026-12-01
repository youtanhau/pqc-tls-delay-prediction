"""Nested group cross-validation for published post-quantum TLS p95 TTFB."""
from pathlib import Path
import hashlib
import json
import platform
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/network_grid.csv'
OUT = ROOT / 'results'
NUM = ['mtu', 'rtt_ms', 'loss_pct']
CAT = ['host', 'openssl', 'tls_config']
TARGET = 'p95_ms'
SEEDS = (7, 42, 2026)


def prepare_data():
    data = pd.read_csv(DATA)
    groups = data[NUM].astype(str).agg('|'.join, axis=1)
    assert len(data) == 720 and groups.nunique() == 60
    assert not data[NUM + CAT + [TARGET]].isna().any().any()
    assert not data[NUM + CAT].duplicated().any()
    assert groups.value_counts().eq(12).all()
    return data, groups


def features(categories):
    return ColumnTransformer([
        ('numeric', StandardScaler(), NUM),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categories),
    ])


def models():
    mlp = TransformedTargetRegressor(
        regressor=MLPRegressor(solver='lbfgs', max_iter=3000, random_state=42),
        transformer=StandardScaler(),
    )
    forest = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=1)
    return {
        'median': (make_pipeline(features(CAT), DummyRegressor(strategy='median')), {}),
        'linear': (make_pipeline(features(CAT), LinearRegression()), {}),
        'quadratic_ridge': (make_pipeline(features(CAT), PolynomialFeatures(2, include_bias=False), Ridge()), {'ridge__alpha': [0.1, 1.0, 10.0]}),
        'random_forest': (make_pipeline(features(CAT), forest), {'randomforestregressor__min_samples_leaf': [1, 3, 8], 'randomforestregressor__max_depth': [4, None]}),
        'mlp': (make_pipeline(features(CAT), mlp), {'transformedtargetregressor__regressor__hidden_layer_sizes': [(8,), (16,)], 'transformedtargetregressor__regressor__alpha': [0.1, 1.0, 10.0]}),
        'quadratic_no_tls': (make_pipeline(features(CAT[:-1]), PolynomialFeatures(2, include_bias=False), Ridge()), {'ridge__alpha': [0.1, 1.0, 10.0]}),
    }


def metrics(y, p):
    return {'mae_ms': mean_absolute_error(y, p), 'rmse_ms': root_mean_squared_error(y, p), 'r2': r2_score(y, p)}


def evaluate(data, groups, name, seed, outer, outer_groups, inner_group_col=None):
    x = data[NUM + CAT]
    y = data[TARGET].to_numpy()
    metric_rows, fold_rows, preds = [], [], []
    for model_name, (pipeline, parameters) in models().items():
        prediction = np.empty(len(data))
        assigned = np.zeros(len(data), dtype=int)
        for fold, (train, test) in enumerate(outer.split(x, y, outer_groups), 1):
            assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
            fitted = clone(pipeline)
            best, count = {}, 0
            if parameters:
                if inner_group_col:
                    inner, inner_groups = LeaveOneGroupOut(), data[inner_group_col].iloc[train]
                else:
                    inner, inner_groups = GroupKFold(n_splits=3, shuffle=True, random_state=seed + 14), groups.iloc[train]
                search = GridSearchCV(fitted, parameters, cv=inner, scoring='neg_mean_absolute_error', n_jobs=1)
                with catch_warnings(record=True) as caught:
                    simplefilter('always', ConvergenceWarning)
                    search.fit(x.iloc[train], y[train], groups=inner_groups)
                count = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
                fitted, best = search.best_estimator_, search.best_params_
            else:
                fitted.fit(x.iloc[train], y[train])
            prediction[test] = fitted.predict(x.iloc[test])
            assigned[test] = fold
            fold_rows.append({'protocol': name, 'seed': seed, 'model': model_name, 'fold': fold,
                              'train_rows': len(train), 'test_rows': len(test), 'test_loss': ','.join(map(str, sorted(data.loss_pct.iloc[test].unique()))),
                              'test_rtt': ','.join(map(str, sorted(data.rtt_ms.iloc[test].unique()))), 'params': json.dumps(best),
                              'convergence_warnings': count, **metrics(y[test], prediction[test])})
        assert (assigned > 0).all()
        score = metrics(y, prediction)
        metric_rows.append({'protocol': name,'seed': seed,'model': model_name,**score})
        frame = data[NUM + CAT + [TARGET]].copy()
        frame['protocol'], frame['seed'], frame['model'] = name, seed, model_name
        frame['fold'], frame['prediction_ms'] = assigned, prediction
        preds.append(frame)
        print(f'{name:14s} seed={seed:4d} {model_name:18s} MAE={score["mae_ms"]:7.2f} RMSE={score["rmse_ms"]:7.2f} R2={score["r2"]:7.3f}', flush=True)
    return metric_rows, fold_rows, preds


def main():
    data, groups = prepare_data()
    OUT.mkdir(exist_ok=True)
    protocols = [('grouped', seed, GroupKFold(n_splits=5, shuffle=True, random_state=seed), groups, None) for seed in SEEDS]
    protocols += [('holdout_loss', 0, LeaveOneGroupOut(), data.loss_pct, 'loss_pct'),
                  ('holdout_rtt', 0, LeaveOneGroupOut(), data.rtt_ms, 'rtt_ms')]
    all_scores, all_folds, all_preds = [], [], []
    with threadpool_limits(limits=1):
        for protocol in protocols:
            scores, folds, predictions = evaluate(data, groups, *protocol)
            all_scores.extend(scores); all_folds.extend(folds); all_preds.extend(predictions)
    scores = pd.DataFrame(all_scores)
    predictions = pd.concat(all_preds, ignore_index=True)
    scores.to_csv(OUT/'metrics.csv', index=False)
    pd.DataFrame(all_folds).to_csv(OUT/'folds.csv', index=False)
    predictions.to_csv(OUT/'predictions.csv', index=False)
    summary = scores.groupby(['protocol','model'], sort=False)[['mae_ms','rmse_ms','r2']].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(OUT/'summary.csv', index=False)
    predictions['abs_error_ms'] = (predictions[TARGET]-predictions.prediction_ms).abs()
    predictions.groupby(['protocol','model','tls_config']).abs_error_ms.agg(['mean','count']).reset_index().to_csv(OUT/'by_tls.csv', index=False)
    predictions.groupby(['protocol','model','loss_pct']).abs_error_ms.agg(['mean','count']).reset_index().to_csv(OUT/'by_loss.csv', index=False)
    sensitivity = []
    for (protocol, seed, model), subset in predictions.groupby(['protocol','seed','model']):
        raw = subset.prediction_ms.to_numpy()
        actual = subset[TARGET].to_numpy()
        sensitivity.append({'protocol': protocol, 'seed': seed, 'model': model,
                            'negative_predictions': int((raw < 0).sum()),
                            'raw_mae_ms': metrics(actual,raw)['mae_ms'],
                            'clipped_mae_ms': metrics(actual,np.maximum(raw,0))['mae_ms']})
    pd.DataFrame(sensitivity).to_csv(OUT/'physical_sensitivity.csv',index=False)
    data.groupby('loss_pct')[['p50_ms','p95_ms','p99_ms']].median().to_csv(OUT/'observed_delay.csv')
    meta = {'python':platform.python_version(),'platform':platform.platform(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'data_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'rows':len(data),'groups':int(groups.nunique()),'seeds':SEEDS}
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('All results generated in',OUT)


if __name__ == '__main__':
    main()
