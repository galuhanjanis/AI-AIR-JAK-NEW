"""AI AIR-JAK inference and explainability backend.

Derived from GAT_BiLSTM_AT_Jakarta_Single_Pollutant_Grouped_SHAP_All_Stations_Fix(1).ipynb.
The notebook trains six INDEPENDENT GAT -> BiLSTM -> attention models; this module
uses their saved checkpoints, graph, per-pollutant scalers, and SHAP CSV/PNG.
No fitting/training occurs during inference. No STL or Transformer is present
in the source notebook, so neither is included here.

Expected artifacts (results_GAT_BiLSTM_AT_Single/<run>/):
    graph_attention_prior.csv
    PM10/best_model.pt, PM10/scaling_parameters.npz, PM10/SHAP/...
    PM2_5/..., SO2/..., CO/..., O3/..., NO2/...
    run_manifest.json  (optional but recommended)

Usage:
    service = AirJakModel('results_....zip', 'AQI_Jakarta_2024_2025_No_Congestion.csv')
    print(service.stations, service.pollutants)
    result = service.predict('1', 'CO')  # latest complete history, 1-hour ahead
    data = service.get_shap('1', 'CO')  # precomputed from notebook

    # CLI: python air_jak_model.py --artifacts results.zip --data data.csv --list
    # CLI: python air_jak_model.py --artifacts results.zip --data data.csv --station 1 --pollutant CO --plot-shap plot.png

The source data should contain prior observed pollutant concentrations, traffic,
meteorology, coordinates, and a datetime or Date + Waktu column. Times are assumed
local hourly Jakarta times (WIB) as in the source notebook. A prediction is a
concentration forecast, not an emission-inventory estimate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ALL_POLLUTANTS = ('PM10', 'PM2.5', 'SO2', 'CO', 'O3', 'NO2')
METEO = ('Temperature', 'Dew Point', 'Relative Humidity', 'Pressure', 'Wind Speed',
         'Precipitation', 'Cloud Cover', 'Boundary Layer Height', 'Solar Radiation')
TRAFFIC = ('Speed', 'Vehicle Number')
WIND_OHE = tuple('Wind_dir_' + s for s in ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'))
CYCLICAL = ('hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos',
            'is_weekend', 'is_rush_hour', 'is_holiday')


def safe_name(x: Any) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(x))


def feature_label(feature: str) -> Optional[str]:
    """Match notebook's signed-SHAP aggregation, excluding observation masks."""
    name = str(feature)
    if name.endswith('__observed'):
        return None
    if name in WIND_OHE:
        return 'Wind Direction (8 sectors)'
    if name in ('month_sin', 'month_cos'):
        return 'Monthly Seasonality'
    if name in ('hour_sin', 'hour_cos'):
        return 'Hour of Day'
    if name in ('dow_sin', 'dow_cos'):
        return 'Day of Week'
    return name


class GraphAttention(nn.Module):
    """Exact layer structure and state_dict keys from source notebook."""
    def __init__(self, fin: int, fout: int, heads: int, use_distance_prior: bool = True):
        super().__init__()
        if fout % heads:
            raise ValueError('GAT output dimension must be divisible by heads')
        self.heads = heads
        self.d = fout // heads
        self.use_distance_prior = use_distance_prior
        self.fc = nn.Linear(fin, fout, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, self.d))
        self.att_dst = nn.Parameter(torch.empty(heads, self.d))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        b, t, n, _ = x.shape
        h = self.fc(x).reshape(b, t, n, self.heads, self.d)
        dst = torch.einsum('btnhd,hd->bthn', h, self.att_dst)
        src = torch.einsum('btnhd,hd->bthn', h, self.att_src)
        scores = F.leaky_relu(dst.unsqueeze(-1) + src.unsqueeze(-2), negative_slope=.2)
        if self.use_distance_prior:
            scores = scores + adj.clamp_min(1e-12).log()
        scores = scores.masked_fill(adj <= 0, float('-inf'))
        alpha = torch.softmax(scores, dim=-1)
        out = torch.einsum('bthij,btjhd->btihd', alpha, h).reshape(b, t, n, -1)
        return out, alpha


class SpatialTemporalNet(nn.Module):
    """GAT-BiLSTM-temporal attention, one target pollutant per checkpoint."""
    def __init__(self, fin: int, gat_dim: int = 32, lstm_hidden: int = 32,
                 dropout: float = .1, heads: int = 4, use_distance_prior: bool = True):
        super().__init__()
        self.spatial_1 = GraphAttention(fin, gat_dim, heads, use_distance_prior)
        self.spatial_2 = GraphAttention(gat_dim, gat_dim, heads, use_distance_prior)
        self.spatial_norm = nn.LayerNorm(gat_dim)
        self.bilstm = nn.LSTM(gat_dim, lstm_hidden, batch_first=True, bidirectional=True)
        self.temporal_attention = nn.Sequential(
            nn.Linear(2 * lstm_hidden, lstm_hidden), nn.Tanh(), nn.Linear(lstm_hidden, 1))
        self.head = nn.Sequential(nn.LayerNorm(2 * lstm_hidden), nn.Dropout(dropout),
                                  nn.Linear(2 * lstm_hidden, 1))

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor,
                return_embeddings: bool = False):
        b, t, n, _ = x.shape
        z, a1 = self.spatial_1(x, adjacency)
        z = torch.relu(z)
        z2, a2 = self.spatial_2(z, adjacency)
        spatial = self.spatial_norm(torch.relu(z2) + z)
        seq = spatial.permute(0, 2, 1, 3).reshape(b * n, t, -1)
        temporal, _ = self.bilstm(seq)
        weights = torch.softmax(self.temporal_attention(temporal), dim=1)
        context = (weights * temporal).sum(dim=1)
        pred = self.head(context).reshape(b, n, 1)
        if return_embeddings:
            return {
                'prediction': pred,
                'spatial': spatial,
                'spatiotemporal': temporal.reshape(b, n, t, -1).permute(0, 2, 1, 3),
                'spatial_attention_layer1': a1,
                'spatial_attention_layer2': a2,
                'temporal_attention': weights.reshape(b, n, t).permute(0, 2, 1),
            }
        return pred


@dataclass
class Prediction:
    station_id: str
    station_name: str
    pollutant: str
    last_observed_time: str
    forecast_time: str
    forecast_horizon_hours: int
    prediction: float
    unit: str
    available_observations_last_window: int
    expected_observations_last_window: int

    def to_dict(self):
        return asdict(self)


class AirJakModel:
    """UI-facing facade for saved independent pollutant models and SHAP reports.

    `.predict(...)` returns a single selected station/pollutant.
    `.predict_all(...)` returns a DataFrame for all station/pollutant pairs.
    `.get_shap(...)` uses notebook-created grouped SHAP (no recomputation).
    `.compute_shap(...)` optionally calculates Gradients SHAP for a specific
        station and timestamp (computationally expensive; controlled background).

    A ZIP is extracted to a private temporary directory with path traversal
    protection and cleaned up via `.close()` or `with AirJakModel(...) as m:`.
    """
    def __init__(self, artifacts: str | Path, data_csv: str | Path,
                 device: str = 'cpu'):
        self._temp = None
        self.device = torch.device(device)
        self.artifact_source = Path(artifacts)
        self.data_csv = Path(data_csv)
        if not self.data_csv.is_file():
            raise FileNotFoundError(f'Original hourly data CSV missing: {self.data_csv}')
        self.root = self._resolve_artifacts(self.artifact_source)
        manifest_path = self.root / 'run_manifest.json'
        self.manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
        self.lookback = int(self.manifest.get('lookback', 48))
        self.horizon = int(self.manifest.get('horizon', 1))
        self.gat_dim = int(self.manifest.get('gat_dim', 32))
        self.gat_heads = int(self.manifest.get('gat_heads', 4))
        self.lstm_hidden = int(self.manifest.get('lstm_hidden', 32))
        self.use_distance_prior = bool(self.manifest.get('gat_use_distance_prior', True))
        self.adjacency_df = pd.read_csv(self.root / 'graph_attention_prior.csv', index_col=0)
        self.stations = [str(x) for x in self.adjacency_df.index]
        self.adjacency_df.columns = [str(x) for x in self.adjacency_df.columns]
        if set(self.adjacency_df.columns) != set(self.stations):
            raise ValueError('Graph prior must have matching row and column station IDs')
        self.adjacency_df = self.adjacency_df.reindex(columns=self.stations)
        self.adjacency = torch.tensor(self.adjacency_df.to_numpy(np.float32), device=self.device)
        if not torch.isfinite(self.adjacency).all():
            raise ValueError('Graph contains invalid numbers')
        self.raw = self._load_data(self.data_csv)
        self.station_names = self.raw.groupby('Station_ID')['Station_Name'].first().to_dict()
        self.models: dict[str, SpatialTemporalNet] = {}
        self.scale: dict[str, dict[str, np.ndarray | list[str]]] = {}
        self.pollutants = [p for p in ALL_POLLUTANTS if self._model_folder(p).is_dir() and
                           (self._model_folder(p) / 'best_model.pt').exists()]
        if not self.pollutants:
            raise FileNotFoundError('No trained independent-pollutant checkpoints found under artifacts')
        self._panels: dict[str, tuple[pd.DatetimeIndex, np.ndarray]] = {}

    def _resolve_artifacts(self, path: Path) -> Path:
        if path.is_dir():
            direct = path / 'graph_attention_prior.csv'
            if direct.exists():
                return path
            found = sorted(path.rglob('graph_attention_prior.csv'))
            if len(found) == 1:
                return found[0].parent
            raise FileNotFoundError('Specify one run directory containing graph_attention_prior.csv')
        if not path.is_file() or path.suffix.lower() != '.zip':
            raise FileNotFoundError(f'Artifact ZIP or directory not found: {path}')
        tmp = tempfile.TemporaryDirectory(prefix='airjak_')
        self._temp = tmp
        root = Path(tmp.name)
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                member = Path(info.filename)
                if member.is_absolute() or '..' in member.parts:
                    raise ValueError('Unsafe file path in artifact ZIP')
                dest = (root / member).resolve()
                if not dest.is_relative_to(root.resolve()):
                    raise ValueError('Unsafe path in artifact ZIP')
                if info.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, dest.open('wb') as dst:
                        import shutil
                        shutil.copyfileobj(src, dst)
        matches = list(root.rglob('graph_attention_prior.csv'))
        if len(matches) != 1:
            raise ValueError('ZIP must contain exactly one graph_attention_prior.csv')
        return matches[0].parent

    def _model_folder(self, pollutant: str) -> Path:
        return self.root / pollutant.replace('.', '_')

    @staticmethod
    def _load_data(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path, encoding='latin1', low_memory=False)
        df.columns = (df.columns.str.replace('ï»¿', '', regex=False)
                      .str.replace('\ufeff', '', regex=False).str.strip())
        if 'datetime' in df:
            df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
        else:
            if not {'Date', 'Waktu'}.issubset(df.columns):
                raise ValueError('Expected datetime or Date + Waktu columns')
            df['datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Waktu'].astype(str), errors='coerce')
        if 'Station_ID' not in df:
            raise ValueError('Station_ID column missing')
        df['Station_ID'] = df['Station_ID'].astype(str)
        if 'Station_Name' not in df:
            df['Station_Name'] = df['Station_ID']
        for col in (*ALL_POLLUTANTS, *METEO, *TRAFFIC, 'Wind Direction'):
            if col in df:
                df[col] = pd.to_numeric(df[col].replace(['-', '', 'NA', 'null'], np.nan), errors='coerce')
        if 'Wind Direction' in df:
            angle = df['Wind Direction'].where(df['Wind Direction'].between(0, 360))
            idx = np.floor((angle.mod(360) + 22.5) / 45).where(angle.notna()).mod(8)
            for j, col in enumerate(WIND_OHE):
                df[col] = np.where(idx.notna(), (idx == j).astype(float), np.nan)
        dt = df['datetime']
        hour = dt.dt.hour
        dow = dt.dt.dayofweek
        month = dt.dt.month
        df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        df['dow_sin'] = np.sin(2 * np.pi * dow / 7)
        df['dow_cos'] = np.cos(2 * np.pi * dow / 7)
        df['month_sin'] = np.sin(2 * np.pi * (month - 1) / 12)
        df['month_cos'] = np.cos(2 * np.pi * (month - 1) / 12)
        df['is_weekend'] = (dow >= 5).astype(float)
        df['is_rush_hour'] = hour.isin([6, 7, 8, 9, 16, 17, 18, 19]).astype(float)
        if 'is_holiday' in df:
            df['is_holiday'] = pd.to_numeric(df['is_holiday'], errors='coerce')
        df = df.dropna(subset=['datetime', 'Station_ID']).copy()
        # Replicate completeness-based duplicate handling from notebook.
        source_predictors = [c for c in (*ALL_POLLUTANTS, *METEO, *TRAFFIC, *WIND_OHE,
                                         *CYCLICAL) if c in df]
        df['_complete_count'] = df[source_predictors].notna().sum(axis=1)
        df = df.sort_values(['datetime', 'Station_ID', '_complete_count'] + source_predictors,
                            kind='mergesort', na_position='first')
        df = df.drop_duplicates(['datetime', 'Station_ID'], keep='last')
        return df.drop(columns='_complete_count').reset_index(drop=True)

    def _get_scalers(self, pollutant: str) -> dict:
        if pollutant not in self.scale:
            path = self._model_folder(pollutant) / 'scaling_parameters.npz'
            if not path.exists():
                raise FileNotFoundError(f'Scaling parameters missing for {pollutant}: {path}')
            with np.load(path, allow_pickle=False) as z:
                sc = {key: z[key].copy() for key in z.files}
            sc['feature_names'] = [str(x) for x in sc['feature_names']]
            if len(sc['feature_names']) * 2 < 1:
                raise ValueError('Feature configuration missing')
            self.scale[pollutant] = sc
        return self.scale[pollutant]

    def _get_model(self, pollutant: str) -> SpatialTemporalNet:
        if pollutant not in self.pollutants:
            raise ValueError(f'No trained checkpoint for {pollutant}; available: {self.pollutants}')
        if pollutant not in self.models:
            scalers = self._get_scalers(pollutant)
            fin = len(scalers['feature_names']) * 2  # original features + observation indicators
            model = SpatialTemporalNet(fin, self.gat_dim, self.lstm_hidden, .1,
                                       self.gat_heads, self.use_distance_prior)
            checkpoint = self._model_folder(pollutant) / 'best_model.pt'
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            model.load_state_dict(state, strict=True)
            model = model.to(self.device).eval()
            self.models[pollutant] = model
        return self.models[pollutant]

    def _get_panel(self, pollutant: str) -> tuple[pd.DatetimeIndex, np.ndarray]:
        if pollutant not in self._panels:
            features = self._get_scalers(pollutant)['feature_names']
            missing = [c for c in features if c not in self.raw]
            if missing:
                raise ValueError(f'Missing required model input columns for {pollutant}: {missing}')
            hours = pd.date_range(self.raw.datetime.min().floor('h'),
                                  self.raw.datetime.max().ceil('h'), freq='h')
            idx = pd.MultiIndex.from_product([hours, self.stations], names=['datetime', 'Station_ID'])
            source = self.raw.set_index(['datetime', 'Station_ID'])[features]
            panel = source.reindex(idx).to_numpy(dtype=np.float32).reshape(len(hours), len(self.stations), len(features))
            observed = np.isfinite(panel)
            sc = self._get_scalers(pollutant)
            mean = np.asarray(sc['x_mean'], dtype=np.float64)
            scale = np.asarray(sc['x_scale'], dtype=np.float64)
            if np.any(scale == 0):
                raise ValueError('Invalid scaler zero scale')
            # Original notebook imputes with the TRAINING medians, but stores only mean/scale.
            # Recovering medians from the raw CSV is not guaranteed equal to fit-time training median.
            # See warning in README and package setup.
            imputation_file = self._model_folder(pollutant) / 'imputation_medians.npz'
            if imputation_file.exists():
                with np.load(imputation_file, allow_pickle=False) as z:
                    med = z['x_median'].astype(np.float64)
            else:
                # Source notebook does not persist its xmed. Reconstruct training medians
                # ONLY if the input CSV is the exact original training CSV.
                expected_sha = self.manifest.get('dataset_sha256')
                if expected_sha:
                    actual_sha = hashlib.sha256(self.data_csv.read_bytes()).hexdigest()
                    if actual_sha != expected_sha:
                        raise ValueError('Training medians were not saved and data CSV differs from run_manifest. '
                                         'Use original training CSV, or provide imputation_medians.npz.')
                frac = float(self.manifest.get('train_fraction', .70))
                train_end = int(len(hours) * frac)
                train_flat = panel[:train_end].reshape(-1, len(features))
                med = np.nanmedian(train_flat, axis=0)
                med = np.where(np.isfinite(med), med, 0.)
            filled = np.where(observed, panel, med[None, None, :])
            scaled = ((filled - mean[None, None, :]) / scale[None, None, :]).astype(np.float32)
            x_model = np.concatenate([scaled, observed.astype(np.float32)], axis=-1)
            self._panels[pollutant] = (hours, x_model)
        return self._panels[pollutant]

    def _get_input(self, pollutant: str, last_observed_at: str | pd.Timestamp | None = None):
        hours, panel = self._get_panel(pollutant)
        if last_observed_at is None:
            end = len(hours) - 1
        else:
            timestamp = pd.Timestamp(last_observed_at)
            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_convert('Asia/Jakarta').tz_localize(None)
            idx = hours.get_indexer([timestamp])
            if idx[0] < 0:
                raise ValueError('Timestamp not present in hourly data. Select an exact hour.')
            end = int(idx[0])
        if end - self.lookback + 1 < 0:
            raise ValueError(f'Need {self.lookback} hourly history records')
        window = panel[end - self.lookback + 1:end + 1]
        if not np.isfinite(window).all():
            raise ValueError('Nonfinite input found after scaling')
        return torch.from_numpy(window).unsqueeze(0).to(self.device), hours[end]

    def predict(self, station_id: str, pollutant: str, last_observed_at=None) -> Prediction:
        station_id = str(station_id)
        if station_id not in self.stations:
            raise ValueError(f'Unknown station {station_id}. Available: {self.stations}')
        model = self._get_model(pollutant)
        x, end = self._get_input(pollutant, last_observed_at)
        with torch.inference_mode():
            scaled = model(x, self.adjacency)[0, self.stations.index(station_id), 0].item()
        sc = self._get_scalers(pollutant)
        pred = float(scaled * float(sc['y_scale'][0]) + float(sc['y_mean'][0]))
        mask = x[0, :, self.stations.index(station_id), len(sc['feature_names']):]
        observed_count = int(mask.sum().item())
        unit = 'Original data unit (verify source CSV metadata)'
        return Prediction(
            station_id=station_id, station_name=str(self.station_names.get(station_id, station_id)),
            pollutant=pollutant, last_observed_time=str(end),
            forecast_time=str(end + pd.Timedelta(hours=self.horizon)),
            forecast_horizon_hours=self.horizon, prediction=pred, unit=unit,
            available_observations_last_window=observed_count,
            expected_observations_last_window=self.lookback * len(sc['feature_names']),
        )

    def predict_all(self, last_observed_at=None) -> pd.DataFrame:
        rows = []
        for pol in self.pollutants:
            model = self._get_model(pol)
            x, end = self._get_input(pol, last_observed_at)
            with torch.inference_mode():
                outputs = model(x, self.adjacency)[0, :, 0].cpu().numpy()
            sc = self._get_scalers(pol)
            values = outputs * sc['y_scale'][0] + sc['y_mean'][0]
            for station, val in zip(self.stations, values):
                rows.append(dict(station_id=station, station_name=self.station_names.get(station, station),
                                 pollutant=pol, forecast_time=str(end + pd.Timedelta(hours=self.horizon)),
                                 prediction=float(val)))
        return pd.DataFrame(rows)

    def historical_predictions(self, station_id: str, pollutant: str, split: str = 'test') -> pd.DataFrame:
        """Read notebook's observed-vs-predicted records for interactive charts."""
        file = self._model_folder(pollutant) / 'predictions_all_splits.csv'
        if not file.exists():
            raise FileNotFoundError(f'Prediction history missing: {file}')
        df = pd.read_csv(file)
        if 'Station_ID' not in df:
            raise ValueError('Expected Station_ID in predictions_all_splits.csv')
        mask = df.Station_ID.astype(str).eq(str(station_id))
        if 'Split' in df:
            mask &= df.Split.astype(str).str.lower().eq(split.lower())
        return df.loc[mask].copy()

    def historical_metrics(self, station_id: str | None = None, pollutant: str | None = None) -> pd.DataFrame:
        file = self.root / 'metrics_by_station_pollutant.csv'
        if not file.exists():
            raise FileNotFoundError(f'Metric CSV missing: {file}')
        df = pd.read_csv(file)
        if station_id is not None:
            df = df[df.Station_ID.astype(str).eq(str(station_id))]
        if pollutant is not None:
            df = df[df.Pollutant.eq(pollutant)]
        return df.copy()

    def get_shap(self, station_id: str, pollutant: str) -> pd.DataFrame:
        """Get trained notebook's precomputed, grouped station/pollutant SHAP.

        Attribution units: model output STANDARDIZED, not physical units.
        Observation masks are excluded from display only, not from model.
        """
        base = self._model_folder(pollutant) / 'SHAP' / 'Per_Station_Per_Pollutant'
        file = base / f'SHAP_grouped_{safe_name(station_id)}_{safe_name(pollutant)}.csv'
        if not file.exists():
            raise FileNotFoundError(f'SHAP report absent: {file}. Run SHAP in notebook first.')
        df = pd.read_csv(file)
        return df.sort_values('Mean_abs_grouped_SHAP', ascending=False).reset_index(drop=True)

    def get_shap_all_stations(self, pollutant: str) -> pd.DataFrame:
        base = self._model_folder(pollutant) / 'SHAP' / 'Aggregated_All_Stations'
        file = base / f'SHAP_aggregated_all_stations_{safe_name(pollutant)}.csv'
        if not file.exists():
            raise FileNotFoundError(f'Aggregated SHAP report absent: {file}')
        return pd.read_csv(file).sort_values('Mean_abs_grouped_SHAP', ascending=False)

    def shap_png_path(self, station_id: str, pollutant: str, aggregate: bool = False) -> Path:
        if aggregate:
            path = (self._model_folder(pollutant) / 'SHAP' / 'Aggregated_All_Stations' /
                    f'SHAP_aggregated_all_stations_{safe_name(pollutant)}.png')
        else:
            path = (self._model_folder(pollutant) / 'SHAP' / 'Per_Station_Per_Pollutant' /
                    f'SHAP_grouped_{safe_name(station_id)}_{safe_name(pollutant)}.png')
        if not path.exists():
            raise FileNotFoundError(f'SHAP PNG not available: {path}')
        return path

    def compute_shap(self, station_id: str, pollutant: str, last_observed_at=None,
                     background_count: int = 8, nsamples: int = 100,
                     seed: int = 42) -> pd.DataFrame:
        """Optional, on-demand Gradient SHAP for selected station/time.

        Uses a fixed selection of prior hourly windows as background. This is
        a LOCAL explanation of one forecast, not the TEST-set global SHAP from
        the notebook. Its baseline therefore may differ from notebook results.
        Avoid for every UI refresh; prefer `.get_shap()` for cached global SHAP.
        """
        import shap
        if station_id not in self.stations:
            raise ValueError(f'Unknown station {station_id}')
        if background_count < 2 or nsamples < 2:
            raise ValueError('background_count and nsamples must be >=2')
        model = self._get_model(pollutant)
        x, end = self._get_input(pollutant, last_observed_at)
        hours, panel = self._get_panel(pollutant)
        end_idx = int(hours.get_indexer([end])[0])
        lo = self.lookback - 1
        hi = end_idx - 1
        if hi < lo:
            raise ValueError('Insufficient prior windows for SHAP background')
        choices = np.linspace(lo, hi, min(background_count, hi-lo+1), dtype=int)
        background = np.stack([panel[k-self.lookback+1:k+1] for k in choices]).astype('float32')
        bkg = torch.from_numpy(background).to(self.device)
        station_index = self.stations.index(str(station_id))
        fixed_adj = self.adjacency

        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = model
                self.register_buffer('fixed_adj', fixed_adj.detach().clone())
            def forward(self, data):
                return self.net(data, self.fixed_adj)[:, station_index, 0:1]

        wrapper = Wrapper().to(self.device).eval()
        np_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        try:
            np.random.seed(seed)
            torch.manual_seed(seed)
            with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                explainer = shap.GradientExplainer(wrapper, bkg)
                try:
                    values = explainer.shap_values(x, nsamples=nsamples, rseed=seed)
                except TypeError:
                    values = explainer.shap_values(x, nsamples=nsamples)
            if isinstance(values, list):
                values = values[0]
            sv = np.asarray(values, dtype=np.float64)
            if sv.ndim == 5 and sv.shape[-1] == 1:
                sv = sv[..., 0]
            if sv.shape != tuple(x.shape):
                raise ValueError(f'Unexpected SHAP shape {sv.shape}, expected {tuple(x.shape)}')
            names = [*self._get_scalers(pollutant)['feature_names'],
                     *(f'{n}__observed' for n in self._get_scalers(pollutant)['feature_names'])]
            totals = sv.sum(axis=(1, 2))[0]
            grouped: dict[str, float] = {}
            for name, value in zip(names, totals):
                label = feature_label(name)
                if label is not None:
                    grouped[label] = grouped.get(label, 0.) + float(value)
            return pd.DataFrame([{'Feature_Group': k, 'Signed_SHAP': v, 'Abs_SHAP': abs(v)}
                                 for k, v in grouped.items()]).sort_values('Abs_SHAP', ascending=False)
        finally:
            np.random.set_state(np_state)
            torch.random.set_rng_state(torch_state)

    def close(self):
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.close()


def main():
    parser = argparse.ArgumentParser(description='AI AIR-JAK model inference and precomputed SHAP')
    parser.add_argument('--artifacts', required=True, help='Trained notebook results directory or ZIP')
    parser.add_argument('--data', required=True, help='Original hourly Jakarta data CSV')
    parser.add_argument('--station', default=None, help='Station_ID, e.g. 1')
    parser.add_argument('--pollutant', default='CO', choices=ALL_POLLUTANTS)
    parser.add_argument('--at', default=None, help='Last observed hour, e.g. 2025-01-10 12:00')
    parser.add_argument('--list', action='store_true', help='Show station and pollutant options')
    parser.add_argument('--all', action='store_true', help='Predict all stations and pollutants')
    parser.add_argument('--plot-shap', default=None, help='Copy precomputed SHAP PNG to output file')
    parser.add_argument('--local-shap', action='store_true', help='Compute local Gradients SHAP (slow)')
    args = parser.parse_args()
    with AirJakModel(args.artifacts, args.data) as service:
        if args.list:
            print(json.dumps({'stations': service.stations, 'pollutants': service.pollutants}, indent=2))
            return
        if args.all:
            print(service.predict_all(args.at).to_string(index=False))
            return
        if args.station is None:
            parser.error('Specify --station, --list, or --all')
        print(json.dumps(service.predict(args.station, args.pollutant, args.at).to_dict(), indent=2))
        try:
            print('\nSHAP feature importance:\n', service.get_shap(args.station, args.pollutant).head(20).to_string(index=False))
        except FileNotFoundError as exc:
            print('Precomputed SHAP unavailable:', exc)
        if args.plot_shap:
            import shutil
            dest = Path(args.plot_shap)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(service.shap_png_path(args.station, args.pollutant), dest)
            print('Saved SHAP PNG:', dest)
        if args.local_shap:
            print('\nLocal gradient SHAP:\n', service.compute_shap(args.station, args.pollutant, args.at).to_string(index=False))


if __name__ == '__main__':
    main()
