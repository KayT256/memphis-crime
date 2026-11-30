import argparse
import io
import json
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, silhouette_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent


class Recorder:
    def __init__(self):
        self.cells = {}
        self.tables = {}
        self.values = {}
        self.datasets = []
        self._index = None
        self._buffer = io.StringIO()

    @contextmanager
    def cell(self, index):
        self._index = index
        self.cells[index] = []
        with redirect_stdout(self._buffer):
            yield
        self._flush()
        self._index = None

    def _flush(self):
        text = self._buffer.getvalue()
        if text:
            self.cells[self._index].append({"type": "text", "text": text})
        self._buffer.seek(0)
        self._buffer.truncate()

    def display(self, obj):
        self._flush()
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            name = f"cell{self._index}_{len(self.cells[self._index])}"
            self.tables[name] = to_frame(obj)
            self.cells[self._index].append({"type": "table", "name": name})
        else:
            self.cells[self._index].append({"type": "text", "text": repr(obj)})

    def dataset(self, cell, kind, name, data, new_columns):
        self.tables[name] = to_categories(to_frame(data))
        self.datasets.append({'cell': cell, 'kind': kind, 'name': name, 'new_columns': list(new_columns)})

    def figure(self, name, data):
        self._flush()
        self.tables[name] = to_frame(data)
        self.cells[self._index].append({"type": "figure", "name": name})


def to_frame(obj):
    frame = obj.to_frame(name=obj.name if obj.name is not None else "") if isinstance(obj, pd.Series) else obj.copy()
    frame.columns = frame.columns.map(str)
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(lambda value: value if value is None or isinstance(value, str) else str(value))
    return frame


def to_categories(frame):
    for column in frame.columns:
        if frame[column].dtype in (object, 'str') and frame[column].nunique() < len(frame) / 2:
            frame[column] = frame[column].astype('category')
    return frame


def json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(type(value).__name__)


def notebook_cells(notebook_path):
    notebook = json.loads(notebook_path.read_text())
    return [
        {
            "index": index,
            "cell_type": cell["cell_type"],
            "source": "".join(cell["source"]) if cell["cell_type"] == "markdown" else "",
        }
        for index, cell in enumerate(notebook["cells"])
    ]


def run(file_path, rec):
    with rec.cell(5):
        df = pd.read_csv(file_path, dtype={11: str})
        rec.display(df.head())
    rec.dataset(4, 'raw', 'dataset_raw', df, [])

    with rec.cell(8):
        print(f"Rows: {df.shape[0]:,}")
        print(f"Columns: {df.shape[1]}")

    with rec.cell(10):
        rec.display(df.dtypes.astype(str))

    with rec.cell(13):
        rec.display(df.isnull().sum())

    with rec.cell(16):
        top_crimes = df['UCR Description'].value_counts().nlargest(10).reset_index()
        top_crimes.columns = ['Crime Type', 'Count']
        rec.display(top_crimes)

    with rec.cell(17):
        rec.figure('top_crimes', top_crimes)

    with rec.cell(20):
        df['Offense Datetime'] = pd.to_datetime(df['Offense Datetime'], errors='coerce', utc=True)

        df_temporal = df.dropna(subset=['Offense Datetime']).copy()
        rec.display(df_temporal['Offense Datetime'].value_counts().sort_index().reset_index().head())
        rec.display(df_temporal['Offense Datetime'].value_counts().sort_index().reset_index().tail())

    with rec.cell(23):
        df_temporal['YearMonth'] = df_temporal['Offense Datetime'].dt.to_period('M').astype(str)
        rec.display(df_temporal.head())
    rec.dataset(22, 'temporal', 'dataset_temporal', df_temporal[['Offense Datetime', 'YearMonth']], ['YearMonth'])

    with rec.cell(24):
        monthly_crimes = df_temporal['YearMonth'].value_counts().sort_index().reset_index()
        monthly_crimes.columns = ['Month', 'Incident Count']
        rec.display(monthly_crimes.head())

    with rec.cell(26):
        monthly_crimes = monthly_crimes[monthly_crimes['Month'] <= '2026-04']
        rec.figure('monthly_crimes', monthly_crimes)

    with rec.cell(30):
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
        rec.display(pd.concat([df.head(), df.tail()]))

    with rec.cell(32):
        df_clean = df.dropna(subset=['offense_datetime', 'part_one_or_part_two', 'latitude', 'longitude']).copy()
        rec.display(df_clean.head())

    with rec.cell(34):
        df_clean['offense_datetime_local'] = df_clean['offense_datetime'].dt.tz_convert('America/Chicago')
        rec.display(df_clean['offense_datetime_local'].head())

    with rec.cell(36):
        df_clean['hour'] = df_clean['offense_datetime_local'].dt.hour
        df_clean['day_of_week'] = df_clean['offense_datetime_local'].dt.day_name()
        df_clean['month'] = df_clean['offense_datetime_local'].dt.month
        rec.display(df_clean[['hour', 'day_of_week', 'month']].head())

    with rec.cell(37):
        df_clean['is_daytime'] = df_clean['hour'].apply(lambda x: 1 if 6 <= x < 18 else 0)
        rec.display(df_clean['is_daytime'].head())
    clean_columns = ['offense_datetime_local', 'hour', 'day_of_week', 'month', 'is_daytime']
    rec.dataset(35, 'clean', 'dataset_clean', df_clean[clean_columns], clean_columns)

    with rec.cell(39):
        print(f"Rows: {df_clean.shape[0]:,}")
        rec.display(df_clean['is_daytime'].value_counts(normalize=True))
        rec.display(df_clean['part_one_or_part_two'].value_counts(normalize=True))

    with rec.cell(44):
        numeric_features = ['latitude', 'longitude', 'hour', 'month', 'is_daytime']
        X_numeric = df_clean[numeric_features]
        rec.display(X_numeric.head())

    with rec.cell(45):
        X_categorical = pd.get_dummies(df_clean['day_of_week'], drop_first=True)
        rec.display(X_categorical.head())

    with rec.cell(46):
        X = pd.concat([X_numeric, X_categorical], axis=1)
        rec.display(X.head())
    rec.dataset(42, 'features', 'dataset_features', X_categorical, X_categorical.columns)

    with rec.cell(47):
        y = df_clean['part_one_or_part_two']
        rec.display(y.head())

    with rec.cell(48):
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)
        print(f"Training Set: {X_train.shape[0]:,} rows")
        print(f"Validation Set: {X_val.shape[0]:,} rows")
        print(f"Test Set: {X_test.shape[0]:,} rows")

    with rec.cell(50):
        dt_model = DecisionTreeClassifier(max_depth=10, random_state=42)
        rec.display(dt_model.fit(X_train, y_train))

    with rec.cell(51):
        y_val_pred = dt_model.predict(X_val)
        print("Decision Tree Validation Performance:")
        print(classification_report(y_val, y_val_pred))

    with rec.cell(54):
        rf_model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=6)
        rec.display(rf_model.fit(X_train, y_train))

    with rec.cell(55):
        y_val_pred_rf = rf_model.predict(X_val)
        print("Random Forest Validation Performance:")
        print(classification_report(y_val, y_val_pred_rf))

    with rec.cell(58):
        importances = pd.DataFrame({
            'Feature': X_train.columns,
            'Importance': rf_model.feature_importances_
        }).sort_values(by='Importance', ascending=False)

        print("Top 5 Most Important Features:")
        print(importances.head())

    with rec.cell(62):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

    with rec.cell(63):
        knn_model = KNeighborsClassifier(n_neighbors=50, n_jobs=6)
        rec.display(knn_model.fit(X_train_scaled, y_train))

    with rec.cell(64):
        y_val_pred_knn = knn_model.predict(X_val_scaled)

        print("K-Nearest Neighbors Validation Performance:")
        print(classification_report(y_val, y_val_pred_knn))

    with rec.cell(68):
        param_dist = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }

        rf_base = RandomForestClassifier(random_state=42, n_jobs=6)

        random_search = RandomizedSearchCV(
            estimator=rf_base,
            param_distributions=param_dist,
            n_iter=10,
            cv=3,
            scoring='accuracy',
            random_state=42,
            n_jobs=6,
            verbose=2
        )

        random_search.fit(X_train, y_train)
        rec.display(random_search)

    with rec.cell(69):
        best_rf_model = random_search.best_estimator_
        print("Best Hyperparameters Found:")
        print(random_search.best_params_)

    with rec.cell(70):
        print("Tuned Random Forest Validation Performance:")
        y_val_pred_tuned = best_rf_model.predict(X_val)
        print(classification_report(y_val, y_val_pred_tuned))

    with rec.cell(73):
        xgb_model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=10,
            learning_rate=0.05,
            tree_method='hist',
            random_state=42,
            n_jobs=6
        )

        y_train_xgb = y_train.map({1.0: 0, 2.0: 1})
        y_val_xgb = y_val.map({1.0: 0, 2.0: 1})

        rec.display(xgb_model.fit(X_train, y_train_xgb))

    with rec.cell(74):
        y_val_pred_xgb = xgb_model.predict(X_val)

        print("XGBoost Validation Performance:")
        print(classification_report(y_val_xgb, y_val_pred_xgb, target_names=['1.0', '2.0']))

    with rec.cell(78):
        xgb_param_dist = {
            'n_estimators': [100, 300, 500],
            'max_depth': [5, 10, 15],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'subsample': [0.8, 1.0]
        }

        xgb_base = xgb.XGBClassifier(tree_method='hist', random_state=42, n_jobs=6)

        xgb_search = RandomizedSearchCV(
            estimator=xgb_base,
            param_distributions=xgb_param_dist,
            n_iter=10,
            cv=3,
            scoring='accuracy',
            random_state=42,
            n_jobs=6,
            verbose=2
        )

        xgb_search.fit(X_train, y_train_xgb)
        rec.display(xgb_search)

    with rec.cell(79):
        best_xgb = xgb_search.best_estimator_
        print("Best XGBoost Parameters:")
        print(xgb_search.best_params_)

    with rec.cell(80):
        print("Tuned XGBoost Validation Performance:")
        y_val_pred_xgb_tuned = best_xgb.predict(X_val)
        print(classification_report(y_val_xgb, y_val_pred_xgb_tuned, target_names=['1.0 (Part One)', '2.0 (Part Two)']))

    with rec.cell(84):
        mlp_model = MLPClassifier(hidden_layer_sizes=(100, 50, 25), max_iter=300, random_state=42)

        rec.display(mlp_model.fit(X_train_scaled, y_train))

    with rec.cell(85):
        y_val_pred_mlp = mlp_model.predict(X_val_scaled)

        print("Deep Learning Validation Performance:")
        print(classification_report(y_val, y_val_pred_mlp))

    with rec.cell(88):
        y_test_xgb = y_test.map({1.0: 0, 2.0: 1})
        y_test_pred_xgb_tuned = best_xgb.predict(X_test)
        print("Final Tuned XGBoost Test Set Performance:")
        print(classification_report(y_test_xgb, y_test_pred_xgb_tuned, target_names=['1.0', '2.0']))

    with rec.cell(92):
        viz_sample = df_clean.sample(n=50000, random_state=42)
        viz_sample['severity'] = viz_sample['part_one_or_part_two'].map({1.0: 'Part One (Severe)', 2.0: 'Part Two (Minor)'})
        rec.display(viz_sample['severity'].head())

    viz_columns = viz_sample[['latitude', 'longitude', 'hour', 'day_of_week', 'severity']]
    with rec.cell(93):
        rec.figure('severity_map', viz_columns)

    with rec.cell(96):
        rec.figure('severity_by_hour', viz_columns)

    with rec.cell(99):
        rec.figure('severity_by_day', viz_columns)

    with rec.cell(108):
        print("Top NIBRS Offense Groups")
        rec.display(df_clean['nibrs_offense_group'].value_counts())

    with rec.cell(112):
        # Fix data entry typo CRIMES AGAINST PERSON (should be plural)
        df_clean['nibrs_offense_group'] = df_clean['nibrs_offense_group'].replace('CRIMES AGAINST PERSON', 'CRIMES AGAINST PERSONS')
        rec.display(df_clean['nibrs_offense_group'].value_counts())

    with rec.cell(115):
        print("Coordinate Bounds (df_clean):")
        rec.display(df_clean[['latitude', 'longitude']].describe().loc[['min', 'max']])

    with rec.cell(117):
        bad_coords = df_clean[(df_clean['latitude'] < 34.5) | (df_clean['longitude'] > -89.0)]
        rec.display(bad_coords[['latitude', 'longitude']].describe().loc[['min', 'max']])
        print(f"Out-of-bounds records: {len(bad_coords):,} ({len(bad_coords)/len(df_clean)*100:.3f}%)")

    with rec.cell(121):
        df_spatial = df_clean[(df_clean['latitude'] >= 34.5) & (df_clean['longitude'] <= -89.0)].copy()
        print(f"Rows: {len(df_spatial):,}")
        rec.display(df_spatial[['latitude', 'longitude']].describe().loc[['min', 'max']])

    with rec.cell(124):
        lat_mean = df_spatial['latitude'].mean()
        lon_mean = df_spatial['longitude'].mean()

        df_spatial['y_km'] = (df_spatial['latitude'] - lat_mean) * 111.32
        df_spatial['x_km'] = (df_spatial['longitude'] - lon_mean) * 111.32 * np.cos(np.radians(lat_mean))

        rec.display(df_spatial[['latitude', 'longitude', 'x_km', 'y_km']].head())
    rec.dataset(122, 'spatial', 'dataset_spatial', df_spatial[['nibrs_offense_group', 'y_km', 'x_km']], ['y_km', 'x_km'])

    with rec.cell(127):
        prop_crimes = df_spatial[df_spatial['nibrs_offense_group'] == 'CRIMES AGAINST PROPERTY']
        pers_crimes = df_spatial[df_spatial['nibrs_offense_group'] == 'CRIMES AGAINST PERSONS']

        sample_size = 25000
        whole_sample = df_spatial.sample(n=sample_size, random_state=42).copy()

        slices = {
            'Daytime Property':   prop_crimes[prop_crimes['is_daytime'] == 1].sample(n=sample_size, random_state=42).copy(),
            'Nighttime Property': prop_crimes[prop_crimes['is_daytime'] == 0].sample(n=sample_size, random_state=42).copy(),
            'Daytime Personal':   pers_crimes[pers_crimes['is_daytime'] == 1].sample(n=sample_size, random_state=42).copy(),
            'Nighttime Personal': pers_crimes[pers_crimes['is_daytime'] == 0].sample(n=sample_size, random_state=42).copy(),
        }

        for name, subset in slices.items():
            print(f"{name:20s}: {len(subset):,} rows")

    with rec.cell(131):
        X_all_km = df_spatial[['x_km', 'y_km']].values
        hier_sample = df_spatial.sample(n=8000, random_state=42).copy()
        X_hier_km = hier_sample[['x_km', 'y_km']].values
        rec.display(X_hier_km)

    with rec.cell(134):
        baseline_metrics = []

        for k in range(2, 13):
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            km_labels = km.fit_predict(X_all_km)
            km_sil = silhouette_score(X_all_km, km_labels, sample_size=10000, random_state=42)

            hc = AgglomerativeClustering(n_clusters=k)
            hc_labels = hc.fit_predict(X_hier_km)
            hc_sil = silhouette_score(X_hier_km, hc_labels)

            baseline_metrics.append({
                'K': k,
                'KMeans_Inertia_M': round(km.inertia_ / 1e6, 2),
                'KMeans_Silhouette': round(km_sil, 4),
                'Hierarchical_Silhouette': round(hc_sil, 4)
            })

        metrics_df = pd.DataFrame(baseline_metrics)
        rec.display(metrics_df)

    with rec.cell(138):
        rec.figure('elbow', metrics_df)

    with rec.cell(142):
        rec.figure('baseline_silhouette', metrics_df)

    with rec.cell(145):
        best_k = int(metrics_df.loc[metrics_df['KMeans_Silhouette'].idxmax(), 'K'])
        print(f"Best K-Means K by Silhouette Score: K = {best_k}")

        hier_sample['kmeans_cluster'] = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(X_hier_km).astype(str)
        hier_sample['hier_cluster'] = AgglomerativeClustering(n_clusters=best_k, linkage='ward').fit_predict(X_hier_km).astype(str)
        rec.values['best_k'] = best_k

    hier_columns = hier_sample[['latitude', 'longitude', 'kmeans_cluster', 'hier_cluster']]
    with rec.cell(147):
        rec.figure('kmeans_map', hier_columns)

    with rec.cell(150):
        rec.figure('hier_map', hier_columns)

    with rec.cell(155):
        EARTH_RADIUS_M = 6371008.8
        k = 50
        kdist_frames = []

        for label, subset in slices.items():
            coords_rad = np.radians(subset[['latitude', 'longitude']].values)
            nn = NearestNeighbors(n_neighbors=k, metric='haversine', algorithm='ball_tree', n_jobs=5)
            nn.fit(coords_rad)
            distances_rad, _ = nn.kneighbors(coords_rad)

            k_dist_m = np.sort(distances_rad[:, k - 1]) * EARTH_RADIUS_M
            p25, p50, p75, p90 = np.percentile(k_dist_m, [25, 50, 75, 90])
            print(f"{label:20s} | 50th-NN (m) -> 25%: {p25:.0f}m | 50%: {p50:.0f}m | 75%: {p75:.0f}m | 90%: {p90:.0f}m")

            idx = np.arange(0, len(k_dist_m), 10)
            kdist_frames.append(pd.DataFrame({
                'Sorted_Index': idx,
                'Distance_m': k_dist_m[idx],
                'Slice': label
            }))

        kdist_df = pd.concat(kdist_frames, ignore_index=True)
        rec.values['k'] = k

    with rec.cell(159):
        rec.figure('kdist', kdist_df)

    with rec.cell(163):
        eps_candidates_m = [200, 250, 300, 350, 400]
        min_samples = 50
        sweep_rows = []

        for eps_m in eps_candidates_m:
            eps_rad = eps_m / EARTH_RADIUS_M
            for name, subset in slices.items():
                coords_rad = np.radians(subset[['latitude', 'longitude']].values)
                labels = DBSCAN(
                    eps=eps_rad,
                    min_samples=min_samples,
                    metric='haversine',
                    algorithm='ball_tree',
                    n_jobs=5
                ).fit_predict(coords_rad)

                counts = pd.Series(labels).value_counts()
                n_noise = counts.get(-1, 0)
                non_noise = counts.drop(labels=[-1], errors='ignore')

                sweep_rows.append({
                    'eps_m': eps_m,
                    'Slice': name,
                    'Hotspots': len(non_noise),
                    'In_Hotspots_%': round(((len(labels) - n_noise) / len(labels)) * 100, 1),
                    'Largest_Cluster_Share_%': round((non_noise.max() / non_noise.sum()) * 100, 1) if len(non_noise) > 0 else 0.0
                })

        sweep_df = pd.DataFrame(sweep_rows)
        rec.display(sweep_df)

    with rec.cell(165):
        rec.figure('sweep_hotspots', sweep_df)

    with rec.cell(167):
        rec.figure('sweep_in_hotspots', sweep_df)

    with rec.cell(169):
        rec.figure('sweep_largest_share', sweep_df)

    with rec.cell(173):
        eps_m = 300
        eps_rad = eps_m / EARTH_RADIUS_M
        min_samples = 50

        all_datasets = {'Whole Data (All Crimes)': whole_sample, **slices}
        comparison_rows = []

        for name, subset in all_datasets.items():
            coords_rad = np.radians(subset[['latitude', 'longitude']].values)
            coords_km = subset[['x_km', 'y_km']].values

            # Tuned Haversine DBSCAN (300m)
            db_labels = DBSCAN(
                eps=eps_rad,
                min_samples=min_samples,
                metric='haversine',
                algorithm='ball_tree',
                n_jobs=5
            ).fit_predict(coords_rad)
            subset['dbscan_cluster'] = db_labels

            # Adaptive HDBSCAN
            hdb_labels = HDBSCAN(
                min_cluster_size=min_samples,
                min_samples=min_samples,
                copy=True,
                n_jobs=5
            ).fit_predict(coords_km)
            subset['hdbscan_cluster'] = hdb_labels

            for algo_name, labels in [('DBSCAN (300m)', db_labels), ('HDBSCAN (Adaptive)', hdb_labels)]:
                counts = pd.Series(labels).value_counts()
                n_noise = counts.get(-1, 0)
                non_noise = counts.drop(labels=[-1], errors='ignore')
                mask = labels != -1

                sil = silhouette_score(
                    coords_km[mask],
                    labels[mask],
                    sample_size=min(10000, int(mask.sum())),
                    random_state=42
                ) if len(non_noise) > 1 else np.nan

                comparison_rows.append({
                    'Slice': name,
                    'Algorithm': algo_name,
                    'Hotspots': len(non_noise),
                    'In_Hotspots_%': round(((len(labels) - n_noise) / len(labels)) * 100, 1),
                    'Largest_Share_%': round((non_noise.max() / non_noise.sum()) * 100, 1) if len(non_noise) > 0 else 0.0,
                    'NonNoise_Silhouette': round(sil, 4) if pd.notna(sil) else np.nan
                })

        comp_df = pd.DataFrame(comparison_rows)
        rec.display(comp_df)
    slice_columns = ['Slice', 'dbscan_cluster', 'hdbscan_cluster']
    rec.dataset(172, 'slices', 'dataset_slices', pd.concat(
        [subset[['dbscan_cluster', 'hdbscan_cluster']].assign(Slice=name)[slice_columns] for name, subset in all_datasets.items()]
    ), slice_columns)

    with rec.cell(176):
        rec.figure('density_benchmark', comp_df)

    with rec.cell(179):
        grid_frames = []
        for name, subset in slices.items():
            time_of_day, crime_type = name.split(' ')
            tmp = subset[['longitude', 'latitude', 'dbscan_cluster', 'street_name', 'zip_code', 'ucr_description']].copy()
            tmp['Time_of_Day'] = time_of_day
            tmp['Crime_Type'] = crime_type
            tmp['Color_Group'] = np.where(
                tmp['dbscan_cluster'] == -1,
                'Noise',
                'H' + ((tmp['dbscan_cluster'] * 7) % 12).astype(str)
            )
            grid_frames.append(tmp)

        grid_df = pd.concat(grid_frames, ignore_index=True)
        print(f"Combined grid_df shape: {grid_df.shape}")
        rec.display(grid_df.head())
    rec.dataset(178, 'grid', 'dataset_grid', grid_df, ['Time_of_Day', 'Crime_Type', 'Color_Group'])

    with rec.cell(181):
        rec.figure('hotspot_grid', grid_df)

    CELL_SIZE_KM = 0.30

    def get_hotspots(df_slice, cluster_col='dbscan_cluster'):
        return df_slice[df_slice[cluster_col] != -1].copy()

    def get_grid_cells(hot_df):
        gx = np.floor(hot_df['x_km'] / CELL_SIZE_KM).astype(int)
        gy = np.floor(hot_df['y_km'] / CELL_SIZE_KM).astype(int)
        return set(zip(gx, gy))

    def compare_hotspot_footprints(name_a, name_b):
        hot_a = get_hotspots(slices[name_a])
        hot_b = get_hotspots(slices[name_b])

        cells_a = get_grid_cells(hot_a)
        cells_b = get_grid_cells(hot_b)
        jaccard_pct = (len(cells_a & cells_b) / len(cells_a | cells_b)) * 100

        return {
            'Comparison (A vs. B)': f'{name_a} vs. {name_b}',
            'Area_A_km2': round(len(cells_a) * (CELL_SIZE_KM ** 2), 2),
            'Area_B_km2': round(len(cells_b) * (CELL_SIZE_KM ** 2), 2),
            'Grid_Jaccard_IoU_%': round(jaccard_pct, 1),
        }

    with rec.cell(188):
        pairs = [
            ('Daytime Property', 'Daytime Personal'),
            ('Nighttime Property', 'Nighttime Personal'),
            ('Daytime Property', 'Nighttime Property'),
            ('Daytime Personal', 'Nighttime Personal'),
        ]

        overlap_df = pd.DataFrame([compare_hotspot_footprints(a, b) for a, b in pairs])
        rec.display(overlap_df)

    def safe_mode(series):
        clean = series.dropna()
        return str(clean.mode().iloc[0]) if len(clean) > 0 else 'Unknown'

    def profile_top_hotspots(slice_name, top_n=5):
        hot = get_hotspots(slices[slice_name])
        rows = []
        for cid, grp in hot.groupby('dbscan_cluster'):
            rows.append({
                'Cluster': cid,
                'Crimes': len(grp),
                'ZIP': safe_mode(grp['zip_code']),
                'Precinct': safe_mode(grp['precinct']),
                'Top_Street': safe_mode(grp['street_name']),
                'Top_Offense': safe_mode(grp['ucr_description']),
                'Lat': round(grp['latitude'].mean(), 3),
                'Lon': round(grp['longitude'].mean(), 3),
            })
        return (
            pd.DataFrame(rows)
            .sort_values('Crimes', ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )

    with rec.cell(192):
        for name in slices.keys():
            print(f"\n=== Top 5 Largest Hotspots: {name} ===")
            rec.display(profile_top_hotspots(name, top_n=5))

    def hotspot_comparison_points(name_a, name_b, label_a, label_b, label_shared):
        hot_a = get_hotspots(slices[name_a])
        hot_b = get_hotspots(slices[name_b])

        shared_cells = get_grid_cells(hot_a) & get_grid_cells(hot_b)

        keys_a = zip(
            np.floor(hot_a['x_km'] / CELL_SIZE_KM).astype(int),
            np.floor(hot_a['y_km'] / CELL_SIZE_KM).astype(int)
        )
        keys_b = zip(
            np.floor(hot_b['x_km'] / CELL_SIZE_KM).astype(int),
            np.floor(hot_b['y_km'] / CELL_SIZE_KM).astype(int)
        )

        in_shared_a = np.array([k in shared_cells for k in keys_a])
        only_b = np.array([k not in shared_cells for k in keys_b])

        shared_pts = hot_a[in_shared_a].copy()
        shared_pts['Zone_Type'] = label_shared

        a_only_pts = hot_a[~in_shared_a].copy()
        a_only_pts['Zone_Type'] = label_a

        b_only_pts = hot_b[only_b].copy()
        b_only_pts['Zone_Type'] = label_b

        cols = ['latitude', 'longitude', 'street_name', 'zip_code', 'precinct', 'ucr_description', 'Zone_Type']
        return pd.concat([shared_pts[cols], a_only_pts[cols], b_only_pts[cols]], ignore_index=True)

    with rec.cell(197):
        rec.figure('comparison_map_1', hotspot_comparison_points(
            'Daytime Property', 'Daytime Personal',
            label_a='Property-Only Hotspot',
            label_b='Personal-Only Hotspot',
            label_shared='Shared Core (Both Crime Types)',
        ))

    with rec.cell(198):
        rec.figure('comparison_map_2', hotspot_comparison_points(
            'Nighttime Property', 'Nighttime Personal',
            label_a='Property-Only Hotspot',
            label_b='Personal-Only Hotspot',
            label_shared='Shared Core (Both Crime Types)',
        ))

    with rec.cell(199):
        rec.figure('comparison_map_3', hotspot_comparison_points(
            'Daytime Property', 'Nighttime Property',
            label_a='Daytime-Only',
            label_b='Nighttime-Only',
            label_shared='Persistent Core (Day & Night)',
        ))

    with rec.cell(200):
        rec.figure('comparison_map_4', hotspot_comparison_points(
            'Daytime Personal', 'Nighttime Personal',
            label_a='Daytime-Only (Vanishing After 6 PM)',
            label_b='Nighttime-Only (Emerging After 6 PM)',
            label_shared='Persistent Core (Day & Night)',
        ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=Path, default=ROOT / 'public-safety-incidents-memphis-police-department.csv')
    parser.add_argument('--notebook', type=Path, default=ROOT / 'COMP345_final_project.ipynb')
    parser.add_argument('--out', type=Path, default=ROOT / 'data')
    args = parser.parse_args()

    for path in (args.csv, args.notebook):
        if not path.is_file():
            raise SystemExit(f'Missing input file: {path}')

    cells = notebook_cells(args.notebook)
    rec = Recorder()
    run(args.csv, rec)

    tables_dir = args.out / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)
    for stale in tables_dir.glob('*.parquet'):
        stale.unlink()
    for name, table in rec.tables.items():
        table.to_parquet(tables_dir / f'{name}.parquet', compression='zstd')

    for cell in cells:
        cell['outputs'] = rec.cells.get(cell['index'], [])
    for dataset in rec.datasets:
        dataset['label'] = cells[dataset['cell']]['source'].lstrip('#').strip()
    (args.out / 'notebook.json').write_text(
        json.dumps({'cells': cells, 'values': rec.values, 'datasets': rec.datasets}, indent=1, default=json_default)
    )


if __name__ == '__main__':
    main()
