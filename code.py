import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import warnings
from sklearn.metrics import roc_curve, auc

warnings.filterwarnings("ignore")
np.random.seed(42)

# MNE
import mne
from mne.preprocessing.nirs import optical_density, beer_lambert_law
from mne.preprocessing.nirs import temporal_derivative_distribution_repair as tddr
from mne_nirs.signal_enhancement import short_channel_regression

# sklearn
from sklearn.model_selection import (GroupKFold, GridSearchCV, cross_val_predict)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, roc_auc_score, 
                            confusion_matrix, precision_score, recall_score, f1_score)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.base import clone

# configuration
DATA_DIR = Path("fnirs/raw")
META_CSV = Path("stus.csv")
OUT_DIR = Path("./derivatives_nested_cv")
FIG_DIR = OUT_DIR / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_CACHE = OUT_DIR / "extracted_features.csv"

SF_OUT = 4.0
SHORT_THRESH = 0.02
PRIMARY_TARGET = "req_control"

OUTER_FOLDS = 5
INNER_FOLDS = 4
N_PERMUTATIONS = 1000

K_CANDIDATES = [5, 6, 7, 8, 9, 10, 15, 20]

# plot configuration
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150


# tools

def norm_sid(x):
    s = pd.Series(x, dtype=str).str.extract(r'(\d+)', expand=False)
    s = s.where(s.notna(), pd.Series(x, dtype=str))
    return s.str.zfill(2)

def _clean_desc(x):
    return str(x).strip().upper().replace(" ", "").replace("-", "").replace("_", "")

def preprocess(fpath):
    raw_int = mne.io.read_raw_snirf(fpath, preload=True, verbose="ERROR")
    raw_int.pick(mne.pick_types(raw_int.info, fnirs=True, misc=True))
    raw_od = optical_density(raw_int)
    raw_od = tddr(raw_od)
    try:
        raw_od = short_channel_regression(raw_od, max_dist=SHORT_THRESH)
    except:
        pass
    raw_hb = beer_lambert_law(raw_od)
    if SF_OUT:
        raw_hb.resample(SF_OUT, npad="auto")
    return raw_hb

def get_game_segments(raw):
    descs = [_clean_desc(d) for d in raw.annotations.description]
    onsets = np.asarray(raw.annotations.onset, float)
    is_game = [(d == "G") or d.startswith("G") or "GAME" in d for d in descs]
    g_indices = np.where(is_game)[0]
    
    if len(g_indices) == 0:
        return [(0, raw.n_times, 1)]
    
    F_list = onsets[[d == "F" for d in descs]]
    segments = []
    for gi, g_idx in enumerate(g_indices):
        g_onset = onsets[g_idx]
        nextF = F_list[F_list > g_onset]
        g_end = float(nextF[0]) if len(nextF) > 0 else float(raw.times[-1])
        i0 = np.searchsorted(raw.times, g_onset)
        i1 = min(np.searchsorted(raw.times, g_end), raw.n_times)
        segments.append((i0, i1, gi + 1))
    return segments


# feature extraction

class UltimateFeatureExtractor:
    def __init__(self, sfreq=4.0):
        self.sfreq = sfreq
    
    def extract(self, raw_hb, i0, i1):
        picks_hbo = mne.pick_types(raw_hb.info, fnirs='hbo')
        picks_hbr = mne.pick_types(raw_hb.info, fnirs='hbr')
        
        data_hbo = raw_hb.get_data(picks=picks_hbo)[:, i0:i1]
        data_hbr = raw_hb.get_data(picks=picks_hbr)[:, i0:i1]
        
        ch_names_hbo = [raw_hb.ch_names[i] for i in picks_hbo]
        ch_names_hbr = [raw_hb.ch_names[i] for i in picks_hbr]
        
        features = {}
        
        features.update(self._hbr_stability_variants(data_hbr, ch_names_hbr))
        features.update(self._hbo_stability_variants(data_hbo, ch_names_hbo))
        features.update(self._temporal_features(data_hbr, ch_names_hbr, 'hbr'))
        features.update(self._temporal_features(data_hbo, ch_names_hbo, 'hbo'))
        features.update(self._nonlinear_features(data_hbr, 'hbr'))
        features.update(self._nonlinear_features(data_hbo, 'hbo'))
        features.update(self._entropy_features(data_hbr, 'hbr'))
        features.update(self._entropy_features(data_hbo, 'hbo'))
        features.update(self._derivative_features(data_hbr, 'hbr'))
        features.update(self._derivative_features(data_hbo, 'hbo'))
        features.update(self._coupling_features(data_hbo, data_hbr))
        
        return features
    
    def _hbr_stability_variants(self, data, ch_names):
        feats = {}
        ts = data.mean(axis=0)
        T = len(ts)
        
        if T < 30:
            return feats
        
        for w in [5, 10, 15, 20, 25, 30, 40, 50]:
            if T > w * 2:
                rolling = pd.Series(ts).rolling(w)
                r_std = rolling.std().dropna().values
                
                feats[f'hbr_roll{w}_std_mean'] = np.mean(r_std)
                feats[f'hbr_roll{w}_std_std'] = np.std(r_std)
                feats[f'hbr_roll{w}_std_max'] = np.max(r_std)
                feats[f'hbr_roll{w}_std_min'] = np.min(r_std)
                feats[f'hbr_roll{w}_std_range'] = np.max(r_std) - np.min(r_std)
                feats[f'hbr_roll{w}_std_cv'] = np.std(r_std) / (np.mean(r_std) + 1e-10)
                
                if len(r_std) > 10:
                    feats[f'hbr_roll{w}_std_trend'] = np.polyfit(np.arange(len(r_std)), r_std, 1)[0]
        
        for q in [25, 50, 75]:
            rolling_q = pd.Series(ts).rolling(20).quantile(q/100).dropna().values
            if len(rolling_q) > 5:
                feats[f'hbr_roll_q{q}_mean'] = np.mean(rolling_q)
                feats[f'hbr_roll_q{q}_std'] = np.std(rolling_q)
        
        return feats
    
    def _hbo_stability_variants(self, data, ch_names):
        feats = {}
        ts = data.mean(axis=0)
        T = len(ts)
        
        if T < 30:
            return feats
        
        for w in [5, 10, 15, 20, 25, 30, 40, 50]:
            if T > w * 2:
                rolling = pd.Series(ts).rolling(w)
                r_std = rolling.std().dropna().values
                
                feats[f'hbo_roll{w}_std_mean'] = np.mean(r_std)
                feats[f'hbo_roll{w}_std_std'] = np.std(r_std)
                feats[f'hbo_roll{w}_std_max'] = np.max(r_std)
                feats[f'hbo_roll{w}_std_min'] = np.min(r_std)
                feats[f'hbo_roll{w}_std_range'] = np.max(r_std) - np.min(r_std)
                feats[f'hbo_roll{w}_std_cv'] = np.std(r_std) / (np.mean(r_std) + 1e-10)
                
                if len(r_std) > 10:
                    feats[f'hbo_roll{w}_std_trend'] = np.polyfit(np.arange(len(r_std)), r_std, 1)[0]
        
        for q in [25, 50, 75]:
            rolling_q = pd.Series(ts).rolling(20).quantile(q/100).dropna().values
            if len(rolling_q) > 5:
                feats[f'hbo_roll_q{q}_mean'] = np.mean(rolling_q)
                feats[f'hbo_roll_q{q}_std'] = np.std(rolling_q)
        
        return feats
    
    def _temporal_features(self, data, ch_names, hemo):
        feats = {}
        ts = data.mean(axis=0)
        T = len(ts)
        
        if T < 10:
            return feats
        
        feats[f'{hemo}_mean'] = np.mean(ts)
        feats[f'{hemo}_std'] = np.std(ts)
        feats[f'{hemo}_max'] = np.max(ts)
        feats[f'{hemo}_min'] = np.min(ts)
        feats[f'{hemo}_range'] = np.max(ts) - np.min(ts)
        feats[f'{hemo}_cv'] = np.std(ts) / (np.abs(np.mean(ts)) + 1e-10)
        feats[f'{hemo}_skew'] = stats.skew(ts) if len(ts) > 3 else 0
        feats[f'{hemo}_kurt'] = stats.kurtosis(ts) if len(ts) > 3 else 0
        
        if T > 20:
            third = T // 3
            feats[f'{hemo}_early_mean'] = np.mean(ts[:third])
            feats[f'{hemo}_mid_mean'] = np.mean(ts[third:2*third])
            feats[f'{hemo}_late_mean'] = np.mean(ts[2*third:])
            feats[f'{hemo}_early_late_diff'] = feats[f'{hemo}_late_mean'] - feats[f'{hemo}_early_mean']
        
        return feats
    
    def _nonlinear_features(self, data, hemo):
        feats = {}
        ts = data.mean(axis=0)
        
        if len(ts) < 20:
            return feats
        
        def approx_entropy(x, m=2, r_factor=0.2):
            N = len(x)
            r = r_factor * np.std(x)
            if r < 1e-10:
                return 0
            def phi(m_val):
                patterns = np.array([x[i:i+m_val] for i in range(N - m_val + 1)])
                C = []
                for i in range(len(patterns)):
                    dist = np.max(np.abs(patterns - patterns[i]), axis=1)
                    C.append(np.sum(dist <= r) / len(patterns))
                return np.mean(np.log(np.array(C) + 1e-10))
            return phi(m) - phi(m + 1)
        
        try:
            feats[f'{hemo}_approx_entropy'] = approx_entropy(ts)
        except:
            feats[f'{hemo}_approx_entropy'] = 0
        
        def hurst_approx(x):
            N = len(x)
            if N < 20:
                return 0.5
            max_k = min(N // 4, 50)
            if max_k < 4:
                return 0.5
            RS, ns = [], []
            for n in range(10, max_k):
                subseries = [x[i:i+n] for i in range(0, N - n, n)]
                if len(subseries) < 2:
                    continue
                rs_vals = []
                for s in subseries:
                    mean_s = np.mean(s)
                    cumdev = np.cumsum(s - mean_s)
                    R = np.max(cumdev) - np.min(cumdev)
                    S = np.std(s)
                    if S > 1e-10:
                        rs_vals.append(R / S)
                if len(rs_vals) > 0:
                    RS.append(np.mean(rs_vals))
                    ns.append(n)
            if len(RS) < 3:
                return 0.5
            H = np.polyfit(np.log(ns), np.log(np.array(RS) + 1e-10), 1)[0]
            return np.clip(H, 0, 1)
        
        try:
            feats[f'{hemo}_hurst'] = hurst_approx(ts)
        except:
            feats[f'{hemo}_hurst'] = 0.5
        
        return feats
    
    def _entropy_features(self, data, hemo):
        feats = {}
        ts = data.mean(axis=0)
        
        if len(ts) < 20:
            return feats
        
        def sample_entropy(x, m=2, r_factor=0.2):
            N = len(x)
            r = r_factor * np.std(x)
            if r < 1e-10 or N < m + 2:
                return 0
            def count_matches(patterns, r_val):
                count = 0
                for i in range(len(patterns)):
                    for j in range(i + 1, len(patterns)):
                        if np.max(np.abs(patterns[i] - patterns[j])) <= r_val:
                            count += 1
                return count
            patterns_m = np.array([x[i:i+m] for i in range(N - m)])
            patterns_m1 = np.array([x[i:i+m+1] for i in range(N - m - 1)])
            A = count_matches(patterns_m1, r)
            B = count_matches(patterns_m, r)
            if B == 0:
                return 0
            return -np.log((A + 1e-10) / (B + 1e-10))
        
        try:
            feats[f'{hemo}_sample_entropy'] = sample_entropy(ts)
        except:
            feats[f'{hemo}_sample_entropy'] = 0
        
        def perm_entropy(x, m=3):
            N = len(x)
            if N < m + 1:
                return 0
            patterns = [tuple(np.argsort(x[i:i+m])) for i in range(N-m+1)]
            _, counts = np.unique(patterns, axis=0, return_counts=True)
            probs = counts / len(patterns)
            return -np.sum(probs * np.log2(probs + 1e-10))
        
        try:
            feats[f'{hemo}_perm_entropy'] = perm_entropy(ts)
        except:
            feats[f'{hemo}_perm_entropy'] = 0
        
        return feats
    
    def _derivative_features(self, data, hemo):
        feats = {}
        ts = data.mean(axis=0)
        
        if len(ts) < 10:
            return feats
        
        d1 = np.diff(ts)
        feats[f'{hemo}_d1_mean'] = np.mean(d1)
        feats[f'{hemo}_d1_std'] = np.std(d1)
        feats[f'{hemo}_d1_max'] = np.max(np.abs(d1))
        feats[f'{hemo}_d1_pos_ratio'] = np.mean(d1 > 0)
        
        d2 = np.diff(d1)
        feats[f'{hemo}_d2_mean'] = np.mean(d2)
        feats[f'{hemo}_d2_std'] = np.std(d2)
        
        ts_centered = ts - np.mean(ts)
        zero_crossings = np.sum(np.diff(np.sign(ts_centered)) != 0)
        feats[f'{hemo}_zero_crossing_rate'] = zero_crossings / len(ts)
        
        return feats
    
    def _coupling_features(self, data_hbo, data_hbr):
        feats = {}
        
        hbo_ts = data_hbo.mean(axis=0)
        hbr_ts = data_hbr.mean(axis=0)
        
        if len(hbo_ts) < 10:
            return feats
        
        r, _ = stats.pearsonr(hbo_ts, hbr_ts)
        feats['hbo_hbr_corr'] = r if not np.isnan(r) else 0
        
        for lag in [1, 2, 5]:
            if len(hbo_ts) > lag + 5:
                r_lag, _ = stats.pearsonr(hbo_ts[lag:], hbr_ts[:-lag])
                feats[f'hbo_hbr_corr_lag{lag}'] = r_lag if not np.isnan(r_lag) else 0
        
        feats['hbo_hbr_std_ratio'] = np.std(hbo_ts) / (np.std(hbr_ts) + 1e-10)
        
        if len(hbo_ts) > 40:
            window = 20
            rolling_corr = []
            for i in range(len(hbo_ts) - window):
                r, _ = stats.pearsonr(hbo_ts[i:i+window], hbr_ts[i:i+window])
                if not np.isnan(r):
                    rolling_corr.append(r)
            if len(rolling_corr) > 5:
                feats['hbo_hbr_rolling_corr_mean'] = np.mean(rolling_corr)
                feats['hbo_hbr_rolling_corr_std'] = np.std(rolling_corr)
        
        return feats


# create model grids

def create_model_grids(n_features, n_groups):
    k_values = [k for k in K_CANDIDATES if k < n_features]
    if len(k_values) == 0:
        k_values = [max(1, n_features - 1)]
    
    models = {
        'LogReg_L1L2': (
            Pipeline([
                ('scaler', StandardScaler()),
                ('selector', SelectKBest(f_classif, k='all')),
                ('clf', LogisticRegression(max_iter=2000, class_weight='balanced', solver='saga'))
            ]),
            {
                'selector__k': k_values,
                'clf__penalty': ['l1', 'l2'],
                'clf__C': [0.01, 0.1, 1.0, 10.0]
            }
        ),
        
        'GB': (
            Pipeline([
                ('scaler', StandardScaler()),
                ('selector', SelectKBest(f_classif, k='all')),
                ('clf', GradientBoostingClassifier(random_state=42))
            ]),
            {
                'selector__k': k_values,
                'clf__n_estimators': [30, 50, 100],
                'clf__max_depth': [2, 3, 5],
                'clf__learning_rate': [0.05, 0.1]
            }
        ),
        
        'SVM_Linear': (
            Pipeline([
                ('scaler', StandardScaler()),
                ('selector', SelectKBest(f_classif, k='all')),
                ('clf', SVC(kernel='linear', probability=True, class_weight='balanced'))
            ]),
            {
                'selector__k': k_values,
                'clf__C': [0.01, 0.1, 1.0, 10.0]
            }
        ),
        
        'SVM_RBF': (
            Pipeline([
                ('scaler', StandardScaler()),
                ('selector', SelectKBest(f_classif, k='all')),
                ('clf', SVC(kernel='rbf', probability=True, class_weight='balanced'))
            ]),
            {
                'selector__k': k_values,
                'clf__C': [0.1, 1.0, 10.0],
                'clf__gamma': ['scale', 'auto', 0.01, 0.1]
            }
        ),
        
        'LDA': (
            Pipeline([
                ('scaler', StandardScaler()),
                ('selector', SelectKBest(f_classif, k='all')),
                ('clf', LinearDiscriminantAnalysis())
            ]),
            {
                'selector__k': k_values,
                'clf__solver': ['svd', 'lsqr']
            }
        ),
        
        'RF': (
            Pipeline([
                ('scaler', StandardScaler()),
                ('selector', SelectKBest(f_classif, k='all')),
                ('clf', RandomForestClassifier(class_weight='balanced', random_state=42))
            ]),
            {
                'selector__k': k_values,
                'clf__n_estimators': [50, 100, 200],
                'clf__max_depth': [3, 5, 7, None]
            }
        ),
        
        'KNN': (
            Pipeline([
                ('scaler', StandardScaler()),
                ('selector', SelectKBest(f_classif, k='all')),
                ('clf', KNeighborsClassifier(weights='distance'))
            ]),
            {
                'selector__k': k_values,
                'clf__n_neighbors': [3, 5, 7, 9]
            }
        )
    }
    
    return models


# nested cross validation with gridsearch

def nested_cross_validation_with_gridsearch(X, y, groups, pipeline, param_grid, 
                                            outer_cv, inner_cv_folds=4):
    outer_scores = {
        'accuracy': [], 'balanced_accuracy': [],
        'precision': [], 'recall': [], 'f1': [], 'auc': []
    }
    
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    all_groups = []
    best_params_list = []
    best_k_list = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train = groups[train_idx]
        
        n_unique_groups_train = len(np.unique(groups_train))
        inner_splits = min(inner_cv_folds, n_unique_groups_train)
        if inner_splits < 2:
            inner_splits = 2
        
        inner_cv = GroupKFold(n_splits=inner_splits)
        
        grid_search = GridSearchCV(
            estimator=clone(pipeline),
            param_grid=param_grid,
            cv=inner_cv,
            scoring='balanced_accuracy',
            n_jobs=-1,
            refit=True,
            error_score=0.0
        )
        
        grid_search.fit(X_train, y_train, groups=groups_train)
        
        best_params = grid_search.best_params_
        best_params_list.append(best_params)
        
        best_k = best_params.get('selector__k', 'N/A')
        best_k_list.append(best_k)
        
        final_model = grid_search.best_estimator_
        y_pred = final_model.predict(X_test)
        
        try:
            y_prob = final_model.predict_proba(X_test)[:, 1]
        except:
            y_prob = y_pred.astype(float)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)
        all_groups.extend(groups[test_idx])
        
        outer_scores['accuracy'].append(accuracy_score(y_test, y_pred))
        outer_scores['balanced_accuracy'].append(balanced_accuracy_score(y_test, y_pred))
        outer_scores['precision'].append(precision_score(y_test, y_pred, zero_division=0))
        outer_scores['recall'].append(recall_score(y_test, y_pred, zero_division=0))
        outer_scores['f1'].append(f1_score(y_test, y_pred, zero_division=0))
        
        try:
            if len(np.unique(y_test)) > 1:
                outer_scores['auc'].append(roc_auc_score(y_test, y_prob))
            else:
                outer_scores['auc'].append(0.5)
        except:
            outer_scores['auc'].append(0.5)
        
        print(f"    Fold {fold_idx + 1}: Best params = {best_params}, "
              f"BAcc = {outer_scores['balanced_accuracy'][-1]:.3f}")
    
    return (outer_scores, np.array(all_y_true), np.array(all_y_pred), 
            np.array(all_y_prob), np.array(all_groups), best_params_list, best_k_list)


# permutation

def permutation_test(X, y, groups, pipeline, param_grid, outer_cv, 
                     observed_score, n_permutations=1000, inner_cv_folds=4):
    perm_scores = []
    
    for i in range(n_permutations):
        y_perm = np.random.permutation(y)
        
        try:
            scores, _, _, _, _, _, _ = nested_cross_validation_with_gridsearch(
                X, y_perm, groups, pipeline, param_grid, outer_cv, inner_cv_folds
            )
            perm_scores.append(np.mean(scores['balanced_accuracy']))
        except:
            continue
        
        if (i + 1) % 100 == 0:
            print(f"      Permutation {i+1}/{n_permutations}")
    
    perm_scores = np.array(perm_scores)
    p_value = (np.sum(perm_scores >= observed_score) + 1) / (len(perm_scores) + 1)
    
    return p_value, perm_scores


# main

def main():
    print("=" * 70)
    print("fNIRS Classification - 完整版（含特征保存和可视化）")
    print("=" * 70)
    
    # load meta
    meta = pd.read_csv(META_CSV)
    meta = meta.rename(columns={'id': 'subject', 'work_condition': 'WorkGroup',
                                'game_condition': 'GameCond', 'phase': 'Phase',
                                'phase_num': 'PhaseNum'})
    meta['subject'] = norm_sid(meta['subject'])
    meta['Phase'] = meta['Phase'].astype(str).str.lower()
    game_meta = meta[meta['Phase'] == 'game'].copy()
    
    # feature extraction

    print("\n提取特征...")
    snirf_files = sorted(DATA_DIR.glob("*.snirf"))
    extractor = UltimateFeatureExtractor(sfreq=SF_OUT)
    samples = []
    
    for fpath in snirf_files:
        sid = norm_sid([fpath.stem]).iloc[0]
        subj_rows = game_meta[game_meta['subject'] == sid]
        if len(subj_rows) == 0:
            continue
        
        try:
            raw_hb = preprocess(str(fpath))
        except Exception as e:
            print(f"\n  预处理失败 {fpath.name}: {e}")
            continue
        
        segments = get_game_segments(raw_hb)
        
        for i0, i1, block_id in segments:
            if (i1 - i0) / SF_OUT < 60:
                continue
            
            matched_row = subj_rows[subj_rows['PhaseNum'] == block_id]
            if len(matched_row) == 0:
                continue
            
            current_data = matched_row.iloc[0]
            features = extractor.extract(raw_hb, i0, i1)
            
            samples.append({
                'subject': sid,
                'block': block_id,
                'work_cond': current_data['WorkGroup'],
                'game_cond': current_data['GameCond'],
                PRIMARY_TARGET: current_data[PRIMARY_TARGET],
                **features
            })
        
        print(f".", end="", flush=True)
    
    print(f"\n提取完成: {len(samples)} 样本")
    
    df = pd.DataFrame(samples).reset_index(drop=True)
    
    # save features
    df.to_csv(FEATURE_CACHE, index=False)
    print(f"特征已保存至: {FEATURE_CACHE}")
    
    feature_cols = [c for c in df.columns if c not in 
                   ['subject', 'block', 'work_cond', 'game_cond', PRIMARY_TARGET]]
    
    X_all = df[feature_cols].values.astype(np.float32)
    X_all = np.nan_to_num(X_all, nan=0, posinf=0, neginf=0)
    
    # remove constant features
    non_const = np.std(X_all, axis=0) > 1e-10
    X_all = X_all[:, non_const]
    feature_cols = [f for f, nc in zip(feature_cols, non_const) if nc]
    
    y_continuous = df[PRIMARY_TARGET].values
    groups = df['subject'].values
    
    print(f"特征数: {len(feature_cols)}")
    print(f"总样本数: {len(df)}")
    print(f"总被试数: {len(np.unique(groups))}")
    
    # correlation coefficients prune
    print("\n处理共线性...")
    corr_matrix = pd.DataFrame(X_all, columns=feature_cols).corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
    print(f"移除高共线性特征: {len(to_drop)} 个")
    
    keep_mask = [f not in to_drop for f in feature_cols]
    X_all = X_all[:, keep_mask]
    feature_cols = [f for f in feature_cols if f not in to_drop]
    print(f"剩余特征数: {len(feature_cols)}")
    
    # labelling

    label_strategies = {}
    
    median_val = np.median(y_continuous)
    label_strategies['median'] = (y_continuous >= median_val).astype(float)
    
    mean_val = np.mean(y_continuous)
    label_strategies['mean'] = (y_continuous >= mean_val).astype(float)
    
    q1, q3 = np.percentile(y_continuous, [25, 75])
    q_labels = np.full(len(y_continuous), np.nan)
    q_labels[y_continuous <= q1] = 0
    q_labels[y_continuous >= q3] = 1
    label_strategies['quartile'] = q_labels
    
    km = KMeans(n_clusters=2, random_state=42, n_init=10)
    cluster_labels = km.fit_predict(y_continuous.reshape(-1, 1))
    if y_continuous[cluster_labels == 1].mean() < y_continuous[cluster_labels == 0].mean():
        cluster_labels = 1 - cluster_labels
    label_strategies['kmeans'] = cluster_labels.astype(float)
    
    t1, t2 = np.percentile(y_continuous, [33.33333, 66.66667])
    t_labels = np.full(len(y_continuous), np.nan)
    t_labels[y_continuous <= t1] = 0
    t_labels[y_continuous >= t2] = 1
    label_strategies['tertile'] = t_labels
    
    # cv

    all_results = []
    roc_data = {}  # save ROC
    best_model_per_classifier = {}  # save best model per classifier
    
    for label_name, raw_labels in label_strategies.items():
        print(f"\n{'='*70}")
        print(f"标签策略: {label_name}")
        print(f"{'='*70}")
        
        valid_mask = ~np.isnan(raw_labels)
        n_valid = valid_mask.sum()
        
        if n_valid < 20:
            print(f"样本太少({n_valid}), 跳过")
            continue
        
        X_filtered = X_all[valid_mask]
        y_labels = raw_labels[valid_mask].astype(int)
        groups_filtered = groups[valid_mask]
        
        n_samples = len(X_filtered)
        n_subs_unique = len(np.unique(groups_filtered))
        
        outer_folds = min(OUTER_FOLDS, n_subs_unique)
        if outer_folds < 2:
            outer_folds = 2
        
        inner_folds = min(INNER_FOLDS, n_subs_unique - 1)
        if inner_folds < 2:
            inner_folds = 2
        
        print(f"Subjects: {n_subs_unique}, Samples: {n_samples}")
        print(f"Class 0: {np.sum(y_labels==0)}, Class 1: {np.sum(y_labels==1)}")
        
        outer_cv = GroupKFold(n_splits=outer_folds)
        models = create_model_grids(len(feature_cols), n_subs_unique)
        
        for model_name, (pipeline, param_grid) in models.items():
            print(f"\n--- {model_name} ---")
            
            try:
                (outer_scores, y_true_all, y_pred_all, y_prob_all, groups_all,
                 best_params_list, best_k_list) = nested_cross_validation_with_gridsearch(
                    X_filtered, y_labels, groups_filtered, 
                    pipeline, param_grid, outer_cv, inner_folds
                )
                
                # metrics
                cv_metrics = {
                    'cv_balanced_acc_mean': np.mean(outer_scores['balanced_accuracy']),
                    'cv_balanced_acc_std': np.std(outer_scores['balanced_accuracy']),
                    'cv_precision_mean': np.mean(outer_scores['precision']),
                    'cv_precision_std': np.std(outer_scores['precision']),
                    'cv_recall_mean': np.mean(outer_scores['recall']),
                    'cv_recall_std': np.std(outer_scores['recall']),
                    'cv_f1_mean': np.mean(outer_scores['f1']),
                    'cv_f1_std': np.std(outer_scores['f1']),
                    'cv_auc_mean': np.mean(outer_scores['auc']),
                    'cv_auc_std': np.std(outer_scores['auc'])
                }
                
                # Subject-level
                pred_df = pd.DataFrame({
                    'subject': groups_all,
                    'y_true': y_true_all,
                    'y_pred': y_pred_all,
                    'y_prob': y_prob_all
                })
                
                subj_agg = pred_df.groupby('subject').agg({
                    'y_true': 'first',
                    'y_pred': lambda x: (x.mean() >= 0.5).astype(int),
                    'y_prob': 'mean'
                }).reset_index()
                
                subj_y_true = subj_agg['y_true'].values
                subj_y_pred = subj_agg['y_pred'].values
                subj_y_prob = subj_agg['y_prob'].values
                
                subj_bacc = balanced_accuracy_score(subj_y_true, subj_y_pred)
                subj_precision = precision_score(subj_y_true, subj_y_pred, zero_division=0)
                subj_recall = recall_score(subj_y_true, subj_y_pred, zero_division=0)
                subj_f1 = f1_score(subj_y_true, subj_y_pred, zero_division=0)
                
                try:
                    subj_auc = roc_auc_score(subj_y_true, subj_y_prob)
                except:
                    subj_auc = 0.5
                
                cm = confusion_matrix(subj_y_true, subj_y_pred)
                tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
                subj_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                
                # permutation
                print(f"  运行置换检验 ({N_PERMUTATIONS} 次)...")
                p_value, perm_scores = permutation_test(
                    X_filtered, y_labels, groups_filtered,
                    pipeline, param_grid, outer_cv,
                    cv_metrics['cv_balanced_acc_mean'],
                    n_permutations=N_PERMUTATIONS,
                    inner_cv_folds=inner_folds
                )
                print(f"  p-value: {p_value:.4f}")
                
                # save results
                avg_best_k = np.mean([k for k in best_k_list if isinstance(k, (int, float))])
                
                result = {
                    'label_strategy': label_name,
                    'model': model_name,
                    'n_subjects': n_subs_unique,
                    'n_samples': n_samples,
                    'avg_best_k': avg_best_k,
                    'best_params_fold1': str(best_params_list[0]),
                    **cv_metrics,
                    'subj_balanced_accuracy': subj_bacc,
                    'subj_precision': subj_precision,
                    'subj_recall': subj_recall,
                    'subj_specificity': subj_specificity,
                    'subj_f1': subj_f1,
                    'subj_auc': subj_auc,
                    'subj_p_value': p_value
                }
                
                all_results.append(result)
                
                # save ROC
                key = f"{model_name}"
                if key not in roc_data or cv_metrics['cv_balanced_acc_mean'] > roc_data[key]['bacc']:
                    roc_data[key] = {
                        'y_true': subj_y_true,
                        'y_prob': subj_y_prob,
                        'bacc': cv_metrics['cv_balanced_acc_mean'],
                        'auc': subj_auc,
                        'p_value': p_value,
                        'label_strategy': label_name
                    }
                
                # update classfier performance
                if model_name not in best_model_per_classifier or \
                   cv_metrics['cv_balanced_acc_mean'] > best_model_per_classifier[model_name]['cv_balanced_acc_mean']:
                    best_model_per_classifier[model_name] = {
                        **result,
                        'y_true': subj_y_true,
                        'y_pred': subj_y_pred,
                        'y_prob': subj_y_prob,
                        'confusion_matrix': cm
                    }
                
            except Exception as e:
                print(f"  错误: {e}")
                import traceback
                traceback.print_exc()
    
    # save results

    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values('cv_balanced_acc_mean', ascending=False)
    results_df.to_csv(OUT_DIR / 'nested_cv_results.csv', index=False)
    print(f"\n结果已保存至: {OUT_DIR / 'nested_cv_results.csv'}")
    
    # save performance table
    best_results = []
    for model_name, data in best_model_per_classifier.items():
        best_results.append({
            'Classifier': model_name,
            'Label_Strategy': data['label_strategy'],
            'Best_K': data['avg_best_k'],
            'CV_BAcc_Mean': data['cv_balanced_acc_mean'],
            'CV_BAcc_Std': data['cv_balanced_acc_std'],
            'CV_AUC_Mean': data['cv_auc_mean'],
            'CV_AUC_Std': data['cv_auc_std'],
            'CV_Precision': data['cv_precision_mean'],
            'CV_Recall': data['cv_recall_mean'],
            'CV_F1': data['cv_f1_mean'],
            'Subj_BAcc': data['subj_balanced_accuracy'],
            'Subj_AUC': data['subj_auc'],
            'Subj_Precision': data['subj_precision'],
            'Subj_Recall': data['subj_recall'],
            'Subj_Specificity': data['subj_specificity'],
            'Subj_F1': data['subj_f1'],
            'p_value': data['subj_p_value'],
            'Significant': 'Yes' if data['subj_p_value'] < 0.05 else 'No'
        })
    
    best_df = pd.DataFrame(best_results)
    best_df = best_df.sort_values('CV_BAcc_Mean', ascending=False)
    best_df.to_csv(OUT_DIR / 'best_classifier_performance.csv', index=False)
    print(f"最佳分类器性能表已保存至: {OUT_DIR / 'best_classifier_performance.csv'}")
    
    # Visualisation 1: ROC

    print("\n生成 ROC 曲线...")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(roc_data)))
    
    for (model_name, data), color in zip(roc_data.items(), colors):
        y_true = data['y_true']
        y_prob = data['y_prob']
        p_value = data['p_value']
        auc_score = data['auc']
        label_strat = data['label_strategy']
        
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        
        linestyle = '-' if p_value < 0.05 else '--'
        linewidth = 2.5 if p_value < 0.05 else 1.5
        alpha = 1.0 if p_value < 0.05 else 0.6
        
        sig_marker = '*' if p_value < 0.05 else ''
        label = f"{model_name} ({label_strat}): AUC={auc_score:.3f}{sig_marker}"
        
        ax.plot(fpr, tpr, color=color, linestyle=linestyle, linewidth=linewidth, 
                alpha=alpha, label=label)
    
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Chance (AUC=0.5)')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves for Best Model of Each Classifier\n(Solid=Significant p<0.05, Dashed=Non-significant)', 
                 fontsize=13)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'roc_curves_all_classifiers.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ ROC 曲线已保存: {FIG_DIR / 'roc_curves_all_classifiers.png'}")
    
    # visualisation 2: KNN+tertile confusion matrix

    print("\n生成混淆矩阵（KNN + tertile）...")
    
    if 'KNN' in best_model_per_classifier:
        knn_data = best_model_per_classifier['KNN']
        cm = knn_data['confusion_matrix']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Predicted Low', 'Predicted High'],
                   yticklabels=['Actual Low', 'Actual High'],
                   annot_kws={'size': 16})
        
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        
        bacc = knn_data['subj_balanced_accuracy']
        auc_val = knn_data['subj_auc']
        p_val = knn_data['subj_p_value']
        best_k = knn_data['avg_best_k']
        label_strat = knn_data['label_strategy']
        
        title = f"Confusion Matrix: KNN + {label_strat}\n"
        title += f"(k={best_k:.0f} features, n_neighbors=3)\n"
        title += f"BAcc={bacc:.3f}, AUC={auc_val:.3f}, p={p_val:.4f}"
        if p_val < 0.05:
            title += " *"
        
        ax.set_title(title, fontsize=12)
        
        plt.tight_layout()
        plt.savefig(FIG_DIR / 'confusion_matrix_knn_tertile.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ 混淆矩阵已保存: {FIG_DIR / 'confusion_matrix_knn_tertile.png'}")
    
    # visualisation 3: heatmap（7 classifiers × 5 labeling strategies）

    print("\n生成性能热力图...")
    
    # create pivot table
    pivot_data = results_df.pivot_table(
        values='cv_balanced_acc_mean',
        index='model',
        columns='label_strategy',
        aggfunc='mean'
    )
    
    all_classifiers = ['LogReg_L1L2', 'GB', 'SVM_Linear', 'SVM_RBF', 'LDA', 'RF', 'KNN']
    all_strategies = ['median', 'mean', 'quartile', 'kmeans', 'tertile']
    
    # update
    pivot_data = pivot_data.reindex(index=all_classifiers, columns=all_strategies)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # create heatmap
    mask = pivot_data.isna()
    
    sns.heatmap(pivot_data, annot=True, fmt='.3f', cmap='RdYlGn', 
                center=0.5, vmin=0.4, vmax=0.8, ax=ax,
                mask=mask, linewidths=0.5,
                cbar_kws={'label': 'Balanced Accuracy'})
    
    # mark significance
    for i, model in enumerate(all_classifiers):
        for j, strategy in enumerate(all_strategies):
            # find p
            match = results_df[(results_df['model'] == model) & 
                              (results_df['label_strategy'] == strategy)]
            if len(match) > 0:
                p_val = match.iloc[0]['subj_p_value']
                if p_val < 0.05:
                    ax.text(j + 0.5, i + 0.85, '*', ha='center', va='center',
                           fontsize=16, fontweight='bold', color='black')
                elif p_val < 0.1:
                    ax.text(j + 0.5, i + 0.85, '†', ha='center', va='center',
                           fontsize=14, color='black')
    
    ax.set_xlabel('Labeling Strategy', fontsize=12)
    ax.set_ylabel('Classifier', fontsize=12)
    ax.set_title('Classification Performance (Balanced Accuracy)\n'
                 'Across 7 Classifiers × 5 Labeling Strategies\n'
                 '(*p<0.05, †p<0.1)', fontsize=13)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'performance_heatmap_7x5.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 热力图已保存: {FIG_DIR / 'performance_heatmap_7x5.png'}")
    
    # print best results

    print("\n" + "=" * 70)
    print("最佳结果汇总")
    print("=" * 70)
    
    print("\n各分类器最佳性能:")
    print(best_df[['Classifier', 'Label_Strategy', 'Best_K', 'CV_BAcc_Mean', 
                   'Subj_AUC', 'p_value', 'Significant']].to_string(index=False))
    
    # significant results
    sig_results = results_df[results_df['subj_p_value'] < 0.05]
    print(f"\n统计显著的结果 (p < 0.05): {len(sig_results)} 个")
    if len(sig_results) > 0:
        print(sig_results[['label_strategy', 'model', 'cv_balanced_acc_mean', 
                          'subj_balanced_accuracy', 'subj_p_value']].to_string(index=False))
    
    print(f"\n所有结果已保存至: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
