from __future__ import annotations

import os
import re
import glob
import json
import math
import pickle
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import logging
from loguru import logger
from joblib import Parallel, delayed

from pymbar.timeseries import detect_equilibration
import MDAnalysis as mda
from MDAnalysis.lib.distances import calc_bonds, calc_angles, calc_dihedrals

from alchemlyb.estimators import MBAR
from alchemlyb.parsing.amber import extract_u_nk
from alchemlyb.convergence import forward_backward_convergence, block_average
from alchemlyb.visualisation import (
    plot_convergence,
    plot_mbar_overlap_matrix,
    plot_block_average,
)

import seaborn as sns
import matplotlib.pyplot as plt

from batter.utils import run_with_log, cpptraj
from batter.utils.sdr import validate_sampled_x_masks
from batter.utils.receptor_com import common_receptor_com, sampled_receptor_com
from batter.utils.amber_controls import (
    amber_positional_controls, coion_reference_observation, compare_coion_references,
    legacy_seed_has_preparation_restraints,
)
from batter.config.defaults import DEFAULT_N_BOOTSTRAPS
from batter.analysis.utils import exclude_outliers

BINDING_RECEPTOR_COMPONENTS = {"e", "v", "z", "o", "x"}
MIN_BOOTSTRAP_SAMPLES_PER_WINDOW = 10
MIN_EQUILIBRATION_SAMPLES_PER_WINDOW = 10
MIN_GLOBAL_EQUILIBRATION_POINTS = 10
MAX_MBAR_BOOTSTRAPS = 200


COMPONENTS_DICT = {
    "rest": ["a", "l", "t", "c", "r", "m", "n"],
    "dd": ["e", "v", "f", "w", "x", "o", "s", "z", "d", "y", "m"],
}

# sign that determines direction of contribution to total FE
COMPONENT_DIRECTION_DICT = {
    "m": -1,
    "n": +1,
    "l": +1,
    "e": -1,
    "v": -1,
    "f": +1,
    "w": +1,
    "o": -1,
    "z": -1,
    "d": -1,
    "y": +1,
    "x": +1,
    "Boresch": -1,
    # x transforms bound REF into bound ALT. Subtract the two absolute
    # binding cycles to obtain +release_REF - release_ALT.
    "Boresch_REF": +1,
    "Boresch_ALT": -1,
    "Reduced_TR": -1,
    "Reduced_TR_REF": +1,
    "Reduced_TR_ALT": -1,
}


def _trapezoid(y, x):
    integrator = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if integrator is None:
        raise AttributeError("NumPy provides neither trapezoid nor trapz integration.")
    return integrator(y, x)


def _parse_amber_rst_line(line: str) -> dict[str, str]:
    """Parse an Amber &rst line into keyword fields without assuming spacing."""
    # Amber accepts compact comma-separated and space-separated namelist fields.
    record = line.split("#", 1)[0].split("&end", 1)[0]
    keys = list(re.finditer(r"\b([a-zA-Z][a-zA-Z0-9_]*)\s*=\s*", record))
    return {
        match[1].lower(): record[match.end():keys[i + 1].start() if i + 1 < len(keys) else None].strip(" ,/\n")
        for i, match in enumerate(keys)
    }


def _parse_amber_rst_float(fields: dict[str, str], key: str, line: str) -> float:
    value = fields.get(key)
    if value is None:
        raise ValueError(f"Missing {key}= in restraint line: {line.rstrip()}")
    try:
        return float(value.split(",")[0].strip().lower().replace("d", "e"))
    except ValueError as exc:
        raise ValueError(
            f"Could not parse {key}= value from restraint line: {line.rstrip()}"
        ) from exc


def _parse_amber_rst_natoms(fields: dict[str, str], line: str) -> int:
    iat = fields.get("iat")
    if iat is None:
        raise ValueError(f"Missing iat= in restraint line: {line.rstrip()}")
    atoms = [atom.strip() for atom in iat.split(",") if atom.strip()]
    if not atoms:
        raise ValueError(f"No atoms in iat= field for restraint line: {line.rstrip()}")
    return len(atoms)


class SilenceAlchemlybOnly:
    def __enter__(self):
        logger.disable("alchemlyb")
        logger.disable("alchemlyb.parsing")
        logger.disable("alchemlyb.parsing.amber")
        self._py_loggers = [
            logging.getLogger("alchemlyb"),
            logging.getLogger("alchemlyb.parsing"),
            logging.getLogger("alchemlyb.parsing.amber"),
        ]
        self._prev_levels = [py_logger.level for py_logger in self._py_loggers]
        for py_logger in self._py_loggers:
            py_logger.setLevel(logging.WARNING)

    def __exit__(self, *args):
        logger.enable("alchemlyb")
        logger.enable("alchemlyb.parsing")
        logger.enable("alchemlyb.parsing.amber")
        if hasattr(self, "_py_loggers"):
            for py_logger, prev_level in zip(self._py_loggers, self._prev_levels):
                py_logger.setLevel(prev_level)



_AMBER_NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?"


def _amber_segment_clock(mdout: Path) -> tuple[float | None, float | None]:
    """Read the restart time and integration time step from an Amber mdout header."""
    segment_dt = None
    with mdout.open() as stream:
        for line in stream:
            if match := re.search(rf"\bdt\s*=\s*({_AMBER_NUMBER})", line, re.I):
                segment_dt = float(match[1].lower().replace("d", "e"))
            if match := re.search(
                rf"begin time read from input coords\s*=\s*({_AMBER_NUMBER})", line, re.I
            ):
                return float(match[1].lower().replace("d", "e")), segment_dt
            if " NSTEP =" in line:
                break
    return None, segment_dt


def _combine_dd_solvent_evidence(records) -> dict[str, str]:
    """Preserve one source for each observed solvent positional-restraint state."""
    evidence = {}
    for record in records:
        for mode, source in record.items():
            evidence.setdefault(mode, source)
    if "none" in evidence and "position_restrained" in evidence:
        raise ValueError(
            "Cannot combine traditional DD solvent production from different Hamiltonians: "
            f"free (ntr=0) in {evidence['none']} and position-restrained (ntr=1) in "
            f"{evidence['position_restrained']}. Analyze matching solvent f and w windows."
        )
    return evidence


def _restore_mbar_times(filename: str, df: pd.DataFrame) -> pd.DataFrame:
    """Use reported Amber times when energy blocks pair with NSTEP records.

    These outputs print each MBAR block immediately before its NSTEP record.
    The effective output cadence can differ from bar_intervall (e.g. 20 ps
    rather than 4 ps when ntpr and bar_intervall differ).
    """
    times = []
    pending = False
    is_remd = False
    blocks = 0
    with open(filename) as stream:
        for line in stream:
            is_remd = is_remd or "EXCHANGE#" in line
            if line.startswith("MBAR Energy analysis"):
                blocks += 1
                pending = True
            elif pending and line.startswith(" NSTEP"):
                match = re.search(r"TIME\(PS\)\s*=\s*([-+0-9.eEdD]+)", line)
                if match:
                    times.append(float(match.group(1).replace("D", "e").replace("d", "e")))
                    pending = False
    if not blocks:
        return df
    if not is_remd and (not times or len(times) + int(pending) != blocks):
        # Some non-exchange runs write several energy blocks per NSTEP. There
        # is no unique block-to-record pairing; keep the native parser cadence.
        return df
    # A wall-time cutoff can leave a complete energy block without its timestamp.
    if pending and len(df) == len(times) + 1:
        logger.warning(f"Dropping final MBAR sample without a timestamp: {filename}")
        df = df.iloc[:-1]
    if len(times) != len(df) or not np.all(np.isfinite(times)):
        raise ValueError(f"Cannot align {len(df)} MBAR samples with {len(times)} reported timestamps: {filename}")
    result = df.copy()
    result.index = pd.MultiIndex.from_arrays(
        [times, *[df.index.get_level_values(i) for i in range(1, df.index.nlevels)]],
        names=df.index.names,
    )
    return result


def _is_incomplete_amber_out_error(exc: ValueError) -> bool:
    msg = str(exc)
    incomplete_markers = (
        'no "CONTROL DATA" section found',
        'no "RESULTS" section found',
        'no "ATOMIC" section found',
        "No starting simulation time",
        "no free energy section found",
        'no valid "temp0" record found',
        "does not contain any data",
    )
    return any(marker in msg for marker in incomplete_markers)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def _dataframe_to_json_records(df: pd.DataFrame) -> dict:
    frame = df.reset_index()
    frame.columns = [str(col) for col in frame.columns]
    return {
        "columns": frame.columns.tolist(),
        "records": _json_safe(frame.to_dict(orient="records")),
    }


def _convergence_to_json(convergence: dict) -> dict:
    payload: dict = {}
    for key in ("time_convergence", "block_convergence", "block_timeseries"):
        value = convergence.get(key)
        if isinstance(value, pd.DataFrame):
            payload[key] = _dataframe_to_json_records(value)
    overlap = convergence.get("overlap_matrix")
    if overlap is not None:
        payload["overlap_matrix"] = _json_safe(overlap)
    return payload


class FEAnalysisBase(ABC):
    """
    Minimal interface shared across component analysis routines.

    Attributes
    ----------
    results : dict
        Storage for the scalar FE, uncertainty, convergence tables, and FE
        time series generated by subclasses.
    """

    def __init__(self):
        self.results = {
            "fe": None,  # scalar in 'energy_unit'
            "fe_error": None,  # scalar (same unit)
            "convergence": {},  # dict of dataframes/arrays
            "fe_timeseries": None,  # Nx2 array: [FE, FE_err] across progress fractions
            "fe_timeseries_backward": None,  # Nx2 array from backward convergence
        }

    @abstractmethod
    def run_analysis(self): ...
    @abstractmethod
    def plot_convergence(self, ax=None, **kwargs): ...

    @property
    def fe(self):
        return self.results["fe"]

    @property
    def fe_error(self):
        return self.results["fe_error"]

    @property
    def convergence(self):
        return self.results["convergence"]

    @property
    def fe_timeseries(self):
        return self.results["fe_timeseries"]

    def dump(self, filename="results.json"):
        """Store scalar, timeseries, and plottable convergence data to JSON."""
        fe = float(self.fe) if self.fe is not None else None
        fe_err = float(self.fe_error) if self.fe_error is not None else None
        fets = self.fe_timeseries
        fets_list = fets.tolist() if isinstance(fets, np.ndarray) else fets
        fets_back = self.results.get("fe_timeseries_backward")
        fets_back_list = (
            fets_back.tolist() if isinstance(fets_back, np.ndarray) else fets_back
        )
        payload = {
            "fe": fe,
            "fe_error": fe_err,
            "fe_timeseries": fets_list,
            "fe_timeseries_backward": fets_back_list,
            "convergence": _convergence_to_json(self.convergence),
        }
        for key in (
            "requested_n_bootstraps",
            "effective_n_bootstraps",
            "bootstrap_sample_counts",
            "bootstrap_warning",
            "dd_solvent_restraint_evidence",
            "coion_reference_evidence",
            "x_sampled_masks",
            "ion_guard_evidence",
            "receptor_com_evidence",
        ):
            if key in self.results:
                payload[key] = self.results[key]
        with open(filename, "w") as f:
            json.dump(_json_safe(payload), f, indent=2)


class MBARAnalysis(FEAnalysisBase):
    """
    Post-process a single component with :class:`alchemlyb.estimators.MBAR`.

    Parameters
    ----------
    lig_folder : str
        Absolute path to the ligand work directory.
    component : str
        Component identifier (e.g., ``"e"`` or ``"m"``).
    windows : list[int]
        Lambda windows present for the component.
    temperature : float
        Simulation temperature in Kelvin.
    energy_unit : {"kcal/mol", "kJ/mol", "kT"}, optional
        Output energy unit. Internally every value is accumulated in units of
        ``kT`` and converted before publishing the results.
    analysis_start_step : int, optional
        Discard frames with step <= this value before analysis.
    detect_equil : bool, optional
        When ``True``, detect one global equilibration time and statistical
        inefficiency from all windows on a shared physical-time grid. The
        resulting cutoff and decorrelation time are then applied to every
        window using its native timestamps.
    n_bootstraps : int, optional
        Number of bootstrap samples handed to :class:`MBAR`.
    n_jobs : int, optional
        Level of joblib parallelism when parsing windows.
    load : bool, optional
        When ``True`` reuse cached ``*_df_list.pickle`` files if available.
    """

    def __init__(
        self,
        lig_folder: str,
        component: str,
        windows: List[int],
        temperature: float,
        energy_unit: str = "kcal/mol",
        analysis_start_step: int = 0,
        detect_equil: bool = True,
        n_bootstraps: int = DEFAULT_N_BOOTSTRAPS,
        n_jobs: int = 6,
        load: bool = False,
        dt: float = 0.0,
        ntwx: Optional[int] = None,
    ):
        super().__init__()
        if dt is None or dt <= 0:
            raise ValueError("dt must be > 0 for analysis to convert steps to time.")
        self.lig_folder = lig_folder
        self.result_folder = f"{self.lig_folder}/Results"
        os.makedirs(self.result_folder, exist_ok=True)

        comp_folder = f"{self.lig_folder}/{component}"
        if not os.path.isdir(comp_folder):
            raise ValueError(f"Component folder not found: {comp_folder}")
        self.comp_folder = comp_folder
        self.component = component

        self.windows = windows
        self.temperature = float(temperature)
        if energy_unit not in ("kcal/mol", "kJ/mol", "kT"):
            raise ValueError("energy_unit must be 'kcal/mol', 'kJ/mol', or 'kT'")
        self.energy_unit = energy_unit
        self.kT = 0.0019872041 * self.temperature

        self._output_scale = {"kT": 1.0, "kcal/mol": self.kT, "kJ/mol": 4.184 * self.kT}[energy_unit]

        self.analysis_start_step = max(0, int(analysis_start_step))
        self.dt = float(dt) if dt is not None else 0.0
        self.ntwx = ntwx if ntwx is not None else 0
        logger.debug(
            f"[MBARAnalysis:init] comp={component}, windows={windows}, "
            f"analysis_start_step={self.analysis_start_step}, dt={self.dt}, ntwx={self.ntwx}"
        )

        self.detect_equil = bool(detect_equil)
        self.n_bootstraps = int(n_bootstraps)
        self.n_jobs = int(n_jobs)
        self.load = bool(load)
        self._data_initialized = False

    @staticmethod
    def _time_values(df: pd.DataFrame) -> np.ndarray:
        """Return a dataframe's physical-time index as a float array."""
        if isinstance(df.index, pd.MultiIndex):
            level = "time" if "time" in df.index.names else 0
            values = df.index.get_level_values(level)
        else:
            values = df.index
        try:
            return np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("MBAR sample times must be numeric.") from exc

    @classmethod
    def _sort_by_time(cls, df: pd.DataFrame) -> pd.DataFrame:
        times = cls._time_values(df)
        order = np.argsort(times, kind="stable")
        return df.iloc[order]

    @classmethod
    def _global_effective_energy_timeseries(
        cls, df_list: List[pd.DataFrame]
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Build an OpenMMTools-style summed energy trace on a common time grid."""
        native_series: List[Tuple[np.ndarray, np.ndarray]] = []
        native_steps: List[float] = []

        for win_i, df in enumerate(df_list):
            if win_i >= df.shape[1]:
                raise ValueError(
                    f"Window {win_i} has {df.shape[1]} energy columns; "
                    "cannot select its sampled-state energy."
                )
            times = cls._time_values(df)
            energies = pd.to_numeric(df.iloc[:, win_i], errors="coerce").to_numpy(
                dtype=float
            )
            finite = np.isfinite(times) & np.isfinite(energies)
            if finite.sum() < 2:
                raise ValueError(
                    f"Window {win_i} has fewer than two finite time/energy samples."
                )

            series = pd.Series(energies[finite], index=times[finite])
            # Segment boundaries can contain the same reported Amber time.
            series = series.groupby(level=0, sort=True).mean()
            unique_times = series.index.to_numpy(dtype=float)
            unique_energies = series.to_numpy(dtype=float)
            time_deltas = np.diff(unique_times)
            positive_deltas = time_deltas[time_deltas > 0]
            if positive_deltas.size == 0:
                raise ValueError(f"Window {win_i} has no increasing sample times.")
            native_steps.append(float(np.median(positive_deltas)))
            native_series.append((unique_times, unique_energies))

        common_start = max(times[0] for times, _ in native_series)
        common_end = min(times[-1] for times, _ in native_series)
        common_step = max(native_steps)
        if not math.isfinite(common_step) or common_step <= 0:
            raise ValueError("Could not determine a positive common sampling interval.")
        if common_end < common_start:
            raise ValueError(
                "Lambda windows do not share an overlapping physical-time interval."
            )

        n_common = int(math.floor((common_end - common_start) / common_step)) + 1
        if n_common < MIN_GLOBAL_EQUILIBRATION_POINTS:
            raise ValueError(
                "Only "
                f"{n_common} common-time samples are available; at least "
                f"{MIN_GLOBAL_EQUILIBRATION_POINTS} are required."
            )
        common_times = common_start + np.arange(n_common, dtype=float) * common_step

        aligned = []
        for times, energies in native_series:
            values = np.interp(common_times, times, energies)
            # Removing a constant per window improves numerical conditioning and
            # does not affect equilibration detection or autocorrelation.
            aligned.append(values - values[0])
        effective_energy = np.sum(np.asarray(aligned), axis=0)
        return common_times, effective_energy, common_step

    @classmethod
    def _filter_window_by_time(
        cls, df: pd.DataFrame, cutoff_time: float, spacing_time: float
    ) -> pd.DataFrame:
        """Apply a physical-time cutoff and greedy native-time subsampling."""
        ordered = cls._sort_by_time(df)
        times = cls._time_values(ordered)
        tolerance = max(1.0, abs(cutoff_time)) * 1e-12
        keep_after = times >= cutoff_time - tolerance
        truncated = ordered.iloc[np.flatnonzero(keep_after)]
        if truncated.empty or spacing_time <= 0:
            return truncated

        times = cls._time_values(truncated)
        selected = [0]
        last_time = float(times[0])
        spacing_tolerance = max(1.0, abs(spacing_time)) * 1e-10
        for idx in range(1, len(times)):
            current_time = float(times[idx])
            if current_time - last_time >= spacing_time - spacing_tolerance:
                selected.append(idx)
                last_time = current_time
        return truncated.iloc[selected]

    @classmethod
    def _filter_all_windows_by_time(
        cls,
        df_list: List[pd.DataFrame],
        cutoff_time: float,
        spacing_time: float,
    ) -> List[pd.DataFrame]:
        return [
            cls._filter_window_by_time(df, cutoff_time, spacing_time)
            for df in df_list
        ]

    def _apply_global_equilibration(
        self, df_list: List[pd.DataFrame]
    ) -> Tuple[List[pd.DataFrame], dict]:
        """Detect and apply one time-based equilibration policy to all windows."""
        raw_counts = [int(len(df)) for df in df_list]
        diagnostics: dict = {
            "method": "global_effective_energy_time",
            "enabled": self.detect_equil,
            "status": "disabled" if not self.detect_equil else "pending",
            "time_unit": "ps",
            "time_origin": "after_analysis_start_step",
            "analysis_start_time_ps": self.analysis_start_step * self.dt,
            "minimum_samples_per_window": MIN_EQUILIBRATION_SAMPLES_PER_WINDOW,
            "raw_window_sample_counts": raw_counts,
            "guard_actions": [],
        }
        if not self.detect_equil:
            diagnostics["retained_window_sample_counts"] = raw_counts
            return df_list, diagnostics

        if not raw_counts or min(raw_counts) < MIN_EQUILIBRATION_SAMPLES_PER_WINDOW:
            smallest = min(raw_counts) if raw_counts else 0
            reason = (
                f"The smallest window has {smallest} samples before equilibration "
                f"filtering; at least {MIN_EQUILIBRATION_SAMPLES_PER_WINDOW} are "
                "required. Retaining all available samples."
            )
            logger.warning(f"[MBARAnalysis] {self.component}: {reason}")
            diagnostics.update(
                {
                    "status": "guarded_all_samples",
                    "warning": reason,
                    "retained_window_sample_counts": raw_counts,
                }
            )
            diagnostics["guard_actions"].append("insufficient_raw_samples")
            return df_list, diagnostics

        try:
            common_times, effective_energy, common_step = (
                self._global_effective_energy_timeseries(df_list)
            )
        except ValueError as exc:
            reason = f"Global equilibration detection was skipped: {exc}"
            logger.warning(f"[MBARAnalysis] {self.component}: {reason}")
            diagnostics.update(
                {
                    "status": "guarded_all_samples",
                    "warning": reason,
                    "retained_window_sample_counts": raw_counts,
                }
            )
            diagnostics["guard_actions"].append("global_timeseries_unavailable")
            return df_list, diagnostics

        try:
            with SilenceAlchemlybOnly():
                t0_index, detected_g, detected_neff = detect_equilibration(
                    effective_energy, nskip=10
                )
            t0_index = max(0, min(int(t0_index), len(common_times) - 1))
            detected_g = float(detected_g)
            detected_neff = float(detected_neff)
        except Exception as exc:
            reason = f"Global equilibration detection failed: {exc}"
            logger.warning(f"[MBARAnalysis] {self.component}: {reason}")
            diagnostics.update(
                {
                    "status": "guarded_all_samples",
                    "warning": reason,
                    "retained_window_sample_counts": raw_counts,
                }
            )
            diagnostics["guard_actions"].append("global_detection_failed")
            return df_list, diagnostics

        detected_t0 = float(common_times[t0_index])
        if not math.isfinite(detected_g) or detected_g < 1.0:
            diagnostics["guard_actions"].append("invalid_g_replaced_with_one")
            detected_g = 1.0
        detected_spacing = detected_g * common_step

        diagnostics.update(
            {
                "common_start_time_ps": float(common_times[0]),
                "common_end_time_ps": float(common_times[-1]),
                "common_time_step_ps": float(common_step),
                "common_time_sample_count": int(len(common_times)),
                "detected_t0_index": t0_index,
                "detected_t0_ps": detected_t0,
                "detected_t0_from_production_start_ps": (
                    self.analysis_start_step * self.dt + detected_t0
                ),
                "detected_g_samples": detected_g,
                "detected_g_time_ps": float(detected_spacing),
                "detected_effective_samples": detected_neff,
            }
        )

        # Cap the common cutoff so every native trajectory keeps the minimum
        # number of samples. This is based on physical time, not row count.
        latest_allowed_cutoffs = []
        for df in df_list:
            times = np.sort(self._time_values(df))
            latest_allowed_cutoffs.append(
                float(times[-MIN_EQUILIBRATION_SAMPLES_PER_WINDOW])
            )
        latest_allowed_cutoff = min(latest_allowed_cutoffs)
        applied_t0 = min(detected_t0, latest_allowed_cutoff)
        if applied_t0 < detected_t0:
            diagnostics["guard_actions"].append("equilibration_cutoff_reduced")
            logger.warning(
                f"[MBARAnalysis] {self.component}: global t0 {detected_t0:.6g} ps "
                f"would leave too few samples; using {applied_t0:.6g} ps."
            )

        post_t0 = self._filter_all_windows_by_time(df_list, applied_t0, 0.0)
        post_t0_counts = [int(len(df)) for df in post_t0]

        # If the detected decorrelation time leaves too few samples, find the
        # largest common time spacing that preserves the minimum in every window.
        applied_spacing = detected_spacing
        filtered = self._filter_all_windows_by_time(
            df_list, applied_t0, applied_spacing
        )
        if min(len(df) for df in filtered) < MIN_EQUILIBRATION_SAMPLES_PER_WINDOW:
            low = 0.0
            high = detected_spacing
            for _ in range(50):
                trial = (low + high) / 2.0
                trial_data = self._filter_all_windows_by_time(
                    df_list, applied_t0, trial
                )
                if (
                    min(len(df) for df in trial_data)
                    >= MIN_EQUILIBRATION_SAMPLES_PER_WINDOW
                ):
                    low = trial
                else:
                    high = trial
            applied_spacing = low
            filtered = self._filter_all_windows_by_time(
                df_list, applied_t0, applied_spacing
            )
            diagnostics["guard_actions"].append("decorrelation_spacing_reduced")
            logger.warning(
                f"[MBARAnalysis] {self.component}: global decorrelation time "
                f"{detected_spacing:.6g} ps would leave too few samples; using "
                f"{applied_spacing:.6g} ps. Retained samples may remain correlated."
            )

        retained_counts = [int(len(df)) for df in filtered]
        diagnostics.update(
            {
                "status": (
                    "applied_with_guard"
                    if diagnostics["guard_actions"]
                    else "applied"
                ),
                "latest_guard_cutoff_ps": float(latest_allowed_cutoff),
                "applied_t0_ps": float(applied_t0),
                "applied_t0_from_production_start_ps": (
                    self.analysis_start_step * self.dt + applied_t0
                ),
                "applied_g_time_ps": float(applied_spacing),
                "applied_g_samples_on_common_grid": float(
                    applied_spacing / common_step
                ),
                "post_t0_window_sample_counts": post_t0_counts,
                "retained_window_sample_counts": retained_counts,
            }
        )
        logger.debug(
            f"[MBARAnalysis] {self.component}: global equilibration "
            f"t0={applied_t0:.6g} ps, spacing={applied_spacing:.6g} ps, "
            f"retained={retained_counts}"
        )
        return filtered, diagnostics

    def _cache_settings(self) -> dict:
        return {
            "parser_version": 6,
            "analyzer": type(self).__name__,
            "component": self.component,
            "windows": list(self.windows),
            "temperature": self.temperature,
            "analysis_start_step": self.analysis_start_step,
            "detect_equil": self.detect_equil,
            "dt": self.dt,
            "ntwx": self.ntwx,
        }

    def _finalize_data_list(
        self, df_list: List[pd.DataFrame]
    ) -> List[pd.DataFrame]:
        """Apply global equilibration, annotate, and persist parsed MBAR data."""
        solvent_evidence = {}
        if self.component in {"f", "w"}:
            solvent_evidence = _combine_dd_solvent_evidence(
                df.attrs["dd_solvent_restraint_evidence"] for df in df_list
            )
        coion_observations = [
            observation for frame in df_list for observation in frame.attrs.pop("coion_observations", [])
        ]
        coion_evidence = compare_coion_references(coion_observations)
        df_list, equilibration = self._apply_global_equilibration(df_list)
        for df in df_list:
            if coion_observations:
                df.attrs["coion_reference_evidence"] = coion_evidence
            if solvent_evidence:
                # alchemlyb requires all windows to carry identical attributes.
                df.attrs["dd_solvent_restraint_evidence"] = solvent_evidence
            df.attrs["batter_parse_settings"] = self._cache_settings()
            df.attrs["temperature"] = self.temperature
            df.attrs["energy_unit"] = "kT"

        time_ranges = {}
        for i, df in enumerate(df_list):
            times = self._time_values(df)
            time_ranges[i] = {
                "start": float(np.min(times)) if len(times) else None,
                "end": float(np.max(times)) if len(times) else None,
            }
        df_list_attrs = {
            "component": self.component,
            "temperature": self.temperature,
            "energy_unit": "kT",
            "analysis_start_step": self.analysis_start_step,
            "detect_equil": self.detect_equil,
            "dt": self.dt,
            "win_sizes": {i: len(df) for i, df in enumerate(df_list)},
            "window_time_ranges_ps": time_ranges,
            "equilibration": equilibration,
        }
        with open(
            f"{self.result_folder}/{self.component}_df_list_attrs.json", "w"
        ) as f:
            json.dump(_json_safe(df_list_attrs), f, indent=2)
        cache = Path(self.result_folder) / f"{self.component}_df_list.pickle"
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                pickle.dump(df_list, stream)
                stream.close()
                temporary.replace(cache)
            finally:
                temporary.unlink(missing_ok=True)
        return df_list

    def _effective_n_bootstraps(self) -> int:
        """Return a bootstrap count that is unlikely to stall sparse MBAR fits."""
        requested = max(0, int(self.n_bootstraps))
        counts = [int(len(df)) for df in getattr(self, "_data_list", [])]
        self.results["requested_n_bootstraps"] = requested
        self.results["bootstrap_sample_counts"] = counts

        if requested == 0:
            self.results["effective_n_bootstraps"] = 0
            return 0

        warning: str | None = None
        if not counts or min(counts) <= 0:
            effective = 0
            warning = (
                f"Disabled MBAR bootstrapping for {self.component}: no samples were "
                "available in at least one window."
            )
        else:
            min_samples = min(counts)
            if min_samples < MIN_BOOTSTRAP_SAMPLES_PER_WINDOW:
                effective = 0
                warning = (
                    f"Disabled MBAR bootstrapping for {self.component}: only "
                    f"{min_samples} post-filtered samples in the smallest window "
                    f"(minimum {MIN_BOOTSTRAP_SAMPLES_PER_WINDOW})."
                )
            else:
                effective = min(requested, min_samples, MAX_MBAR_BOOTSTRAPS)
                if effective < requested:
                    warning = (
                        f"Reduced MBAR bootstraps for {self.component} from "
                        f"{requested} to {effective} based on post-filtered sample "
                        f"counts {counts} and maximum {MAX_MBAR_BOOTSTRAPS}."
                    )

        if warning:
            self.results["bootstrap_warning"] = warning
            logger.warning(warning)
        self.results["effective_n_bootstraps"] = int(effective)
        return int(effective)

    # public props used after get_mbar_data()
    @property
    def u_df(self) -> pd.DataFrame:
        return self._u_df

    @property
    def data_list(self) -> List[pd.DataFrame]:
        return self._data_list

    def _set_convergence_fallback(self, reason: str, n_points: int = 10) -> None:
        """Retain only the measured full-data endpoint when diagnostics fail."""
        fe = float(self.results["fe"])
        fe_error = float(self.results["fe_error"])

        fractions = np.linspace(0.1, 1.0, n_points)
        result_series = np.full((n_points, 2), np.nan)
        result_series[-1] = (fe, fe_error)
        kt_series = result_series / self._output_scale

        self.results["fe_timeseries"] = result_series
        self.results["fe_timeseries_backward"] = result_series.copy()
        time_convergence = pd.DataFrame(
            {
                "Forward": kt_series[:, 0],
                "Forward_Error": kt_series[:, 1],
                "Backward": kt_series[:, 0],
                "Backward_Error": kt_series[:, 1],
            },
            index=pd.Index(fractions, name="data_fraction"),
        )
        block_convergence = pd.DataFrame(
            {"FE": np.full(n_points, np.nan), "FE_Error": np.full(n_points, np.nan)},
            index=pd.Index(np.arange(1, n_points + 1), name="block"),
        )
        for frame in (time_convergence, block_convergence):
            frame.attrs["temperature"] = self.temperature
            frame.attrs["energy_unit"] = "kT"
        self.results["convergence"]["time_convergence"] = time_convergence
        self.results["convergence"]["block_convergence"] = block_convergence
        self.results["convergence"]["block_timeseries"] = pd.DataFrame(
            {"FE": np.full(n_points, np.nan), "FE_Error": np.full(n_points, np.nan)},
            index=pd.Index(fractions, name="fraction"),
        )
        self.results["convergence"]["diagnostic_warning"] = reason

    def get_mbar_data(self) -> None:
        """
        Parse and cache the not reduced potentials for all lambda windows.

        Notes
        -----
        The concatenated dataframe is stored in ``self._u_df`` while the list
        of per-window frames is available via :attr:`data_list`.
        """
        pkl = f"{self.result_folder}/{self.component}_df_list.pickle"
        df_list = None
        if self.load and os.path.exists(pkl):
            try:
                with open(pkl, "rb") as f:
                    cached = pickle.load(f)
            except (EOFError, pickle.UnpicklingError):
                cached = None
            if isinstance(cached, list) and len(cached) == len(self.windows) and all(
                isinstance(df, pd.DataFrame)
                and df.attrs.get("batter_parse_settings") == self._cache_settings()
                for df in cached
            ):
                df_list = cached
                if self.component in BINDING_RECEPTOR_COMPONENTS:
                    for i, frame in zip(self.windows, cached):
                        records = []
                        for name, previous in frame.attrs.get("receptor_com_observations", ()):
                            path = Path(self.comp_folder) / f"{self.component}{i:02d}" / Path(name).name
                            observed = sampled_receptor_com(path) if path.is_file() else previous
                            records.append((str(path), observed))
                        frame.attrs["receptor_com_observations"] = records
                if self.component in {"z", "x"}:
                    for i, frame in zip(self.windows, cached):
                        observations = []
                        for name, previous in frame.attrs.get("ion_guard_observations", []):
                            path = Path(self.comp_folder) / f"{self.component}{i:02d}" / Path(name).name
                            if path.is_file():
                                previous = _ion_guard_observation(path)
                                if self.component == "x":
                                    frame.attrs["x_sampled_masks"][path.name] = validate_sampled_x_masks(path)
                            observations.append((str(path), previous))
                        frame.attrs["ion_guard_observations"] = observations
                if cached and "coion_reference_evidence" in cached[0].attrs:
                    previous = cached[0].attrs["coion_reference_evidence"]
                    observations = []
                    for name in previous["verified"] + previous["unverified"]:
                        old_path = Path(name)
                        mdout = Path(self.comp_folder) / old_path.parent.name / old_path.name
                        observed = coion_reference_observation(mdout) if mdout.is_file() else None
                        observations.append(observed or {"input": str(mdout), "centers": None})
                    evidence = compare_coion_references(observations)
                    for frame in cached:
                        frame.attrs["coion_reference_evidence"] = evidence
                logger.debug(f"[MBARAnalysis] Loaded cached data from {pkl}")
            else:
                logger.info(f"[MBARAnalysis] Rebuilding incompatible parsed data in {pkl}")
        if df_list is None:
            logger.debug(f"[MBARAnalysis] Parsing data for component {self.component}")
            df_list = self._get_data_list()

        if self.component in {"f", "w"}:
            evidence = df_list[0].attrs["dd_solvent_restraint_evidence"]
            self.results["dd_solvent_restraint_evidence"] = evidence
            if "unverified" in evidence:
                logger.warning(
                    "Could not verify active Cartesian restraints in DD solvent production {}.",
                    evidence["unverified"],
                )
            if "position_restrained" in evidence:
                logger.warning(
                    "DD solvent production in {} has ntr=1. In standard historical BATTER f/w inputs "
                    "this restrains every ligand atom. The solvent-leg estimate includes no "
                    "release correction for Cartesian restraints.",
                    evidence["position_restrained"],
                )
        if df_list and "coion_reference_evidence" in df_list[0].attrs:
            evidence = df_list[0].attrs["coion_reference_evidence"]
            self.results["coion_reference_evidence"] = evidence
            if evidence["unverified"]:
                logger.warning("Unverified co-ion reference coordinates for {}.", evidence["unverified"])
        if self.component in BINDING_RECEPTOR_COMPONENTS:
            self.results["receptor_com_evidence"] = common_receptor_com(
                item for frame in df_list for item in frame.attrs.get("receptor_com_observations", ())
            )
        if self.component in {"z", "x"}:
            observations = [record for frame in df_list for record in frame.attrs.get("ion_guard_observations", ())]
            self.results["ion_guard_evidence"] = _check_ion_guard_observations(observations)
        if self.component == "x":
            self.results["x_sampled_masks"] = {
                f"x{i:02d}": frame.attrs.get("x_sampled_masks", {}) for i, frame in zip(self.windows, df_list)
            }
        self._data_list = df_list
        # get reduced df_list by substracting the reference U from the lambda simulation
        self._data_list = [df.subtract(df.iloc[:, i], axis=0) for i, df in enumerate(self._data_list)]
        # Per-window provenance stays in the cache and results above. Alchemlyb
        # requires identical attributes to compute forward/backward convergence.
        for frame in self._data_list:
            frame.attrs.pop("ion_guard_observations", None)
            frame.attrs.pop("receptor_com_observations", None)
            frame.attrs.pop("x_sampled_masks", None)
        self._u_df = pd.concat(self._data_list)
        self.timeseries = [df.index.get_level_values("time").values for df in self._data_list]
        self._data_initialized = True

    def run_analysis(self) -> None:
        if not self._data_initialized:
            self.get_mbar_data()

        if len(self._data_list) < 2 or list(self.windows) != list(range(len(self._data_list))):
            raise ValueError(f"{self.component}: a final estimate requires all consecutively numbered sampled windows.")
        grid = np.asarray(self._data_list[0].columns, dtype=float)
        if (grid.ndim != 1 or len(grid) != len(self.windows)
                or not np.all(np.isfinite(grid)) or not np.all(np.diff(grid) > 0)):
            raise ValueError(f"{self.component}: missing sampled windows or inconsistent MBAR evaluation grid: {grid}")
        if not isinstance(self, RESTMBARAnalysis) and (grid[0] != 0 or grid[-1] != 1):
            raise ValueError(f"{self.component}: the sampled alchemical grid must include both lambda 0 and 1.")
        for i, frame in enumerate(self._data_list):
            sampled = np.asarray(frame.index.get_level_values(1).unique(), dtype=float)
            if (len(sampled) != 1 or not np.isclose(sampled[0], grid[i], atol=5.1e-5, rtol=0)
                    or not np.array_equal(frame.columns, grid) or not np.isfinite(frame.to_numpy()).all()):
                raise ValueError(f"{self.component}{i:02d}: sampled lambda or evaluated state energies disagree with the complete MBAR grid.")

        effective_n_bootstraps = self._effective_n_bootstraps()
        mbar = MBAR(n_bootstraps=effective_n_bootstraps)
        mbar.fit(self.u_df)
        self._mbar = mbar

        delta_kT = mbar.delta_f_.iloc[0, -1]
        # Use MBAR's end-to-end uncertainty; adjacent window errors are correlated.
        err_kT = mbar.d_delta_f_.iloc[0, -1]

        self.results["fe"] = float(delta_kT * self._output_scale)
        self.results["fe_error"] = float(err_kT * self._output_scale)

        # plot mbar.delta_f_.T[0] to see the free energy differences between all windows (debug)
        # with error bars from mbar.d_delta_f_.T[0]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.errorbar(
            range(len(mbar.delta_f_.columns)),
            mbar.delta_f_.iloc[0, :],
            yerr=mbar.d_delta_f_.iloc[0, :])
        ax.set_xlabel("Lambda Window Index")
        ax.set_ylabel("Free Energy Difference (kT)")

        plt.title(f"MBAR Free Energy Differences for Component {self.component}")
        plt.tight_layout()
        plt.savefig(f"{self.result_folder}/{self.component}_mbar_delta_f.png", dpi=200)
        plt.close(fig)

        self.results["convergence"]["overlap_matrix"] = mbar.overlap_matrix
        self.results["convergence"]["mbar"] = mbar

        # Convergence summaries are diagnostic; short smoke tests may not have
        # enough frames for alchemlyb's forward/backward slices or 10 blocks.
        diagnostic_points = 10
        window_sample_counts = [len(df) for df in self.data_list]
        try:
            if (
                not window_sample_counts
                or min(window_sample_counts) < diagnostic_points
            ):
                raise ValueError(
                    "too few samples for convergence diagnostics "
                    f"(per-window counts={window_sample_counts}, "
                    f"minimum required={diagnostic_points})"
                )
            with SilenceAlchemlybOnly():
                tc = forward_backward_convergence(
                    self.data_list, "MBAR", error_tol=100, method="default"
                )
                self.results["convergence"]["time_convergence"] = tc

                # forward/backward times (MultiIndex) + FE arrays in the requested output unit
                forward_FE = tc.Forward.values * self._output_scale
                forward_FE_err = tc.Forward_Error.values * self._output_scale
                backward_FE = tc.Backward.values * self._output_scale
                backward_FE_err = tc.Backward_Error.values * self._output_scale

                # fe_timeseries: N x 2 array (value, stderr)
                self.results["fe_timeseries"] = np.column_stack(
                    [forward_FE, forward_FE_err]
                )
                self.results["fe_timeseries_backward"] = np.column_stack(
                    [backward_FE, backward_FE_err]
                )

                # block average (10 blocks)
                ba = block_average(
                    self.data_list,
                    estimator="MBAR",
                    num=diagnostic_points,
                    method="default",
                )
                self.results["convergence"]["block_convergence"] = ba

                block_FE = ba.FE.values * self._output_scale
                block_FE_err = ba.FE_Error.values * self._output_scale
                # pack in a simple dataframe with sequential fraction labels
                self.results["convergence"]["block_timeseries"] = pd.DataFrame(
                    {"FE": block_FE, "FE_Error": block_FE_err},
                    index=np.linspace(0.1, 1.0, len(block_FE)),
                )
        except Exception as exc:
            logger.warning(
                f"[MBARAnalysis] Skipping convergence diagnostics for "
                f"{self.component}: {exc}"
            )
            self._set_convergence_fallback(str(exc))

        # persist
        with open(f"{self.result_folder}/{self.component}_results.pickle", "wb") as f:
            pickle.dump(self.results, f)
        self.dump(f"{self.result_folder}/{self.component}_results.json")

    @staticmethod
    def _extract_all_for_window(
        win_i: int,
        comp_folder: str,
        component: str,
        temperature: float,
        analysis_start_step: int,
        truncate: bool,
        dt: float = 0.004,
        log_level: int = logging.WARNING,
    ) -> pd.DataFrame:
        """
        Extract reduced potentials for a single window.

        Parameters
        ----------
        win_i : int
            Window index within ``self.windows``.
        comp_folder : str
            Component directory.
        component : str
            Component identifier.
        temperature : float
            Simulation temperature in Kelvin.
        analysis_start_step : int
            Discard frames with step <= this value.
        truncate : bool
            Deprecated compatibility argument. Global equilibration filtering is
            applied after every window has been parsed.
        dt : float
            Time step (ps) used to convert analysis_start_step into ps.

        Returns
        -------
        pandas.DataFrame
            Reduced potentials referenced to ``win_i`` in units of ``kT``.
        """
        logger.debug(f"[MBARAnalysis] Extracting window {component}{win_i:02d}")
        win_dir = f"{comp_folder}/{component}{win_i:02d}"
        patterns = [f"{win_dir}/mdin-*.out", f"{win_dir}/md-*.out"]
        mdouts: List[str] = []
        for pat in patterns:
            mdouts.extend(glob.glob(pat))

        if mdouts:

            def _idx(path: str) -> int:
                base = os.path.basename(path)
                m = re.search(r"(?:mdin-|md-)(\d+)\.out$", base)
                return int(m.group(1)) if m else 0

            mdouts = sorted(set(mdouts), key=_idx)

        if legacy_seed_has_preparation_restraints(Path(win_dir)):
            mdouts = [fn for fn in mdouts if Path(fn).name != "mdin-00.out"]
            logger.info(f"Skipping legacy mdin-00 preparation restraints in {win_dir}.")

        if not mdouts:
            raise FileNotFoundError(f"No Amber out files in {win_dir}")

        logger.debug(
            f"[MBARAnalysis] {component}{win_i:02d} using {len(mdouts)} mdout files"
        )

        dfs = []
        solvent_observations = []
        coion_observations = []
        x_mask_checks = {}
        ion_guard_observations = []
        receptor_com_observations = []
        origin = None
        with SilenceAlchemlybOnly():
            for fn in mdouts:
                try:
                    df_part = extract_u_nk(
                        fn, T=temperature, reduced=False, raise_error=False
                    )
                except ValueError as exc:
                    if _is_incomplete_amber_out_error(exc):
                        logger.warning(
                            f"[MBARAnalysis] Skipping incomplete Amber out file: {fn} ({exc})"
                        )
                        continue
                    raise
                df_part = _restore_mbar_times(fn, df_part)
                if not df_part.empty:
                    if not dfs:
                        origin, _ = _amber_segment_clock(Path(fn))
                    cutoff = (origin or 0.0) + analysis_start_step * dt
                    contributes = not analysis_start_step or np.any(MBARAnalysis._time_values(df_part) > cutoff)
                    if component in BINDING_RECEPTOR_COMPONENTS and contributes:
                        receptor_com_observations.append((fn, sampled_receptor_com(Path(fn))))
                    if component in {"z", "x"} and contributes:
                        ion_guard_observations.append((fn, _ion_guard_observation(Path(fn))))
                    if component == "x" and contributes:
                        x_mask_checks[Path(fn).name] = validate_sampled_x_masks(Path(fn))
                    if component in {"y", "z"} and (
                        not analysis_start_step or np.any(MBARAnalysis._time_values(df_part) > cutoff)
                    ):
                        observed = coion_reference_observation(Path(fn))
                        if observed is not None:
                            coion_observations.append(observed)
                    if component in {"f", "w"}:
                        if not analysis_start_step or np.any(MBARAnalysis._time_values(df_part) > cutoff):
                            # GROUP-card conversion removes restraintmask from the
                            # namelist but leaves ntr=1. The executed mdout takes
                            # precedence over any regenerated template or config.
                            ntr = amber_positional_controls(Path(fn)).get("ntr")
                            mode = {"0": "none", "1": "position_restrained"}.get(ntr, "unverified")
                            solvent_observations.append({mode: fn})
                    dfs.append(df_part)

        if not dfs:
            raise FileNotFoundError(f"No parseable Amber out files in {win_dir}")

        solvent_evidence = _combine_dd_solvent_evidence(solvent_observations)
        df = pd.concat(dfs)

        # Amber timestamps include preparation time carried by the first restart.
        start_ps = (origin or 0.0) + analysis_start_step * dt
        if analysis_start_step > 0:
            times = df.index.get_level_values("time")
            df = df[times > start_ps]
        if df.empty:
            raise ValueError(
                f"No MBAR samples remain for {component}{win_i:02d} after "
                f"analysis_start_step={analysis_start_step} ({start_ps:g} ps on the Amber clock)."
            )
        if start_ps:
            df.index = df.index.map(lambda t: (t[0] - start_ps, *t[1:]))
        # Mixed precision spikes guard
        unfiltered_df = df
        df = exclude_outliers(df, iclam=win_i)
        if df.empty:
            df = unfiltered_df
            logger.warning(
                f"[MBARAnalysis] {component}{win_i:02d} WARNING: "
                "outlier filtering removed all samples; using unfiltered data."
            )

        # ``truncate`` is retained for compatibility with callers of this private
        # helper. Equilibration is now detected only after all windows are parsed.
        # subtract reference (this window) to yield reduced potentials
        # do it later
        # ref = df.iloc[:, win_i]
        # df = df.subtract(ref, axis=0)

        if receptor_com_observations:
            df.attrs["receptor_com_observations"] = receptor_com_observations
        if ion_guard_observations:
            df.attrs["ion_guard_observations"] = ion_guard_observations
        if component == "x":
            df.attrs["x_sampled_masks"] = x_mask_checks
        if coion_observations:
            df.attrs["coion_observations"] = coion_observations
        if solvent_evidence:
            df.attrs["dd_solvent_restraint_evidence"] = solvent_evidence
        logger.debug(
            f"[MBARAnalysis] {component}{win_i:02d} final data shape: {df.shape}"
        )
        return df

    def _get_data_list(self) -> List[pd.DataFrame]:
        df_list = Parallel(n_jobs=self.n_jobs)(
            delayed(self._extract_all_for_window)(
                win_i=win_i,
                comp_folder=self.comp_folder,
                component=self.component,
                temperature=self.temperature,
                analysis_start_step=self.analysis_start_step,
                truncate=False,
                dt=self.dt,
            )
            for win_i in range(len(self.windows))
        )
        return self._finalize_data_list(df_list)

    def plot_time_convergence(self, ax=None, **kwargs):
        df = self.results["convergence"]["time_convergence"]
        return plot_convergence(df, ax=ax, **kwargs)

    def plot_overlap_matrix(self, ax=None, **kwargs):
        return plot_mbar_overlap_matrix(
            self.results["convergence"]["overlap_matrix"], ax=ax, **kwargs
        )

    def plot_block_convergence(self, ax=None, **kwargs):
        df = self.results["convergence"]["block_convergence"]
        return plot_block_average(df, ax=ax, **kwargs)

    def plot_convergence(
        self, save_path: Optional[str] = None, title: Optional[str] = None
    ):
        fig, axes = plt.subplot_mosaic(
            [["A", "A", "B"], ["C", "C", "C"]], figsize=(24, 14)
        )
        self.plot_time_convergence(
            ax=axes["A"], units=self.energy_unit, final_error=0.6
        )
        self.plot_overlap_matrix(ax=axes["B"])
        self.plot_block_convergence(
            ax=axes["C"], units=self.energy_unit, final_error=0.6
        )
        axes["A"].set_title("Time Convergence", fontsize=10)
        axes["B"].set_title("Overlap Matrix", fontsize=10)
        axes["C"].set_title("Block Convergence", fontsize=10)
        plt.tight_layout()
        if title:
            plt.suptitle(title, y=1.02)
        if save_path:
            fig.savefig(save_path, dpi=200)
            plt.close(fig)
        else:
            plt.show()


class RESTMBARAnalysis(MBARAnalysis):
    """
    MBAR analysis variant for restraint components that require cpptraj traces.
    """

    @staticmethod
    def _window_nc_list(win_dir: Path) -> List[str]:
        """Return production NetCDF segments for one REST window."""

        def _traj_sort_key(path: Path) -> tuple[int, str]:
            match = re.search(r"(\d+)$", path.stem) or re.search(
                r"(\d+)", path.stem
            )
            idx = int(match.group(1)) if match else -1
            return idx, path.name

        nc_list: List[str] = []
        seen: set[str] = set()
        for pattern in ("mdin-*.nc", "md-*.nc", "md[0-9]*.nc"):
            for path in sorted(win_dir.glob(pattern), key=_traj_sort_key):
                if not path.is_file() or path.name in seen:
                    continue
                seen.add(path.name)
                nc_list.append(path.name)
        if "mdin-00.nc" in nc_list and legacy_seed_has_preparation_restraints(win_dir):
            nc_list.remove("mdin-00.nc")
        return nc_list

    @staticmethod
    def _cmass_trace_list(win_dir: Path) -> List[Path]:
        """Return Amber DUMPAVE traces for one REST window."""

        def _trace_sort_key(path: Path) -> tuple[int, str]:
            match = re.search(r"(\d+)$", path.stem) or re.search(
                r"(\d+)", path.stem
            )
            idx = int(match.group(1)) if match else -1
            return idx, path.name

        segment_paths = [
            path
            for path in sorted(win_dir.glob("cmass-*.txt"), key=_trace_sort_key)
            if path.is_file() and path.stat().st_size > 0
        ]
        if segment_paths:
            return segment_paths

        legacy = win_dir / "cmass.txt"
        if legacy.is_file() and legacy.stat().st_size > 0:
            return [legacy]
        return []

    @staticmethod
    def _read_cmass_values(
        win_dir: Path,
        num_rest: int,
        analysis_start_step: int,
        ntwx: int,
        dt: float,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        cmass_paths = RESTMBARAnalysis._cmass_trace_list(win_dir)
        if not cmass_paths:
            return None

        rows: list[list[float]] = []
        times: list[float] = []
        production_origin = None
        last_time = 0.0
        cutoff = analysis_start_step * dt
        for cmass_path in cmass_paths:
            offset = last_time
            segment_dt = dt
            # Segmented DUMPAVE rows use steps local to each restart. The paired
            # mdout also accounts for unsampled tails and timestep recovery.
            if cmass_path.stem.startswith("cmass-"):
                suffix = cmass_path.stem.removeprefix("cmass-")
                for prefix in ("md-", "mdin-"):
                    mdout = win_dir / f"{prefix}{suffix}.out"
                    if mdout.is_file():
                        start, recorded_dt = _amber_segment_clock(mdout)
                        segment_dt = recorded_dt or dt
                        if start is not None:
                            if production_origin is None:
                                production_origin = start - last_time
                            offset = start - production_origin
                        break
            with open(cmass_path, "r") as fin:
                for line in fin:
                    # Historical NFE collective-variable files used the same
                    # filename and label column zero as MD time, not MD steps.
                    if line.startswith("#") and ("NFE%PMD" in line or "MD time (ps)" in line):
                        return None
                    cols = line.split()
                    if not cols or cols[0].startswith("#"):
                        continue
                    if len(cols) < num_rest + 1:
                        logger.warning(
                            f"[RESTMBAR] Ignoring malformed cmass row in "
                            f"{cmass_path}: expected at least {num_rest + 1} "
                            f"columns, found {len(cols)}"
                        )
                        return None

                    try:
                        raw_step = float(cols[0])
                        values = [float(col) for col in cols[1 : num_rest + 1]]
                    except ValueError:
                        logger.warning(
                            f"[RESTMBAR] Ignoring non-numeric cmass row in {cmass_path}"
                        )
                        return None

                    # Amber DUMPAVE writes one or more initial step-0 rows that
                    # are not present in the NetCDF trajectory.
                    if raw_step <= 0:
                        continue

                    last_time = offset + raw_step * segment_dt
                    if last_time <= cutoff or math.isclose(last_time, cutoff, rel_tol=1e-12):
                        continue
                    rows.append(values)
                    times.append(last_time - cutoff)

        if not rows:
            raise ValueError(
                f"No cmass frames remain in {win_dir} after "
                f"analysis_start_step={analysis_start_step}"
            )
        return np.asarray(rows, dtype=float), np.asarray(times, dtype=float)

    def _extract_restraints_from_windows(self):
        num_win = len(self.windows)
        component = self.component

        def _tag_matches(tag: str) -> bool:
            if component == "t":
                return tag == "#Lig_TR"
            if component == "l":
                return tag in ("#Lig_TR", "#Lig_C", "#Lig_D")
            if component == "c":
                return tag in ("#Lig_C", "#Lig_D")
            if component in ("a", "r"):
                return tag in ("#Rec_C", "#Rec_D")
            if component in ("m", "n"):
                return tag in (
                    "#Rec_C",
                    "#Rec_D",
                    "#Lig_TR",
                    "#Lig_C",
                    "#Lig_D",
                )
            return False

        disang_file = f"{self.comp_folder}/{component}00/disang.rest"
        with open(disang_file, "r") as f:
            disang = f.readlines()

        num_rest = 0
        for line in disang:
            cols = line.split()
            if not cols:
                continue
            tag = cols[-1]
            if _tag_matches(tag):
                num_rest += 1

        rty = ["d"] * num_rest
        rfc = np.zeros([num_win, num_rest], dtype=float)
        req = np.zeros([num_win, num_rest], dtype=float)

        for win in range(num_win):
            dpath = f"{self.comp_folder}/{component}{win:02d}/disang.rest"
            with open(dpath, "r") as fh:
                lines = fh.readlines()
            r = 0
            for line in lines:
                cols = line.split()
                if not cols:
                    continue
                tag = cols[-1]
                if not _tag_matches(tag):
                    continue

                fields = _parse_amber_rst_line(line)
                req[win, r] = _parse_amber_rst_float(fields, "r2", line)
                force = _parse_amber_rst_float(fields, "rk2", line)
                nat = _parse_amber_rst_natoms(fields, line)
                if nat == 2:
                    rty[r] = "d"
                    rfc[win, r] = force
                elif nat == 3:
                    rty[r] = "a"
                    rfc[win, r] = force * (np.pi / 180.0) ** 2
                elif nat == 4:
                    rty[r] = "t"
                    rfc[win, r] = force * (np.pi / 180.0) ** 2
                else:
                    raise ValueError("Unknown restraint natoms")
                r += 1
            if r != num_rest:
                raise ValueError(
                    f"Window {component}{win:02d} has {r} matching restraints; "
                    f"expected {num_rest}"
                )

        return rfc, req, rty, num_rest

    def _get_data_list(self) -> List[pd.DataFrame]:
        rfc, req, rty, num_rest = self._extract_restraints_from_windows()

        df_list = Parallel(n_jobs=self.n_jobs)(
            delayed(self._extract_all_for_window)(
                win_i=win_i,
                comp_folder=self.comp_folder,
                component=self.component,
                temperature=self.temperature,
                analysis_start_step=self.analysis_start_step,
                truncate=False,
                rfc=rfc,
                req=req,
                rty=rty,
                num_rest=num_rest,
                num_win=len(self.windows),
                dt=self.dt,
                ntwx=self.ntwx,
            )
            for win_i in range(len(self.windows))
        )

        return self._finalize_data_list(df_list)

    @staticmethod
    def _extract_all_for_window(
        win_i: int,
        comp_folder: str,
        component: str,
        temperature: float,
        analysis_start_step: int,
        rfc: np.ndarray,
        req: np.ndarray,
        rty: List[str],
        num_rest: int,
        num_win: int,
        truncate: bool,
        dt: float,
        ntwx: int,
    ) -> pd.DataFrame:
        """Compute reduced potentials for REST components from restraint traces."""
        kT = 0.0019872041 * temperature
        win_dir = Path(f"{comp_folder}/{component}{win_i:02d}").resolve()

        cmass_data = RESTMBARAnalysis._read_cmass_values(
            win_dir, num_rest, analysis_start_step, ntwx, dt
        )
        if cmass_data is None:
            nc_list = RESTMBARAnalysis._window_nc_list(win_dir)
            if not nc_list:
                raise FileNotFoundError("No cmass traces or NetCDF trajs for REST window")

            logger.debug(
                f"[RESTMBAR] {component}{win_i:02d} using {len(nc_list)} nc files"
            )

            # generate restraint traces via cpptraj using current topology choice
            def _gen(top_choice: str):
                generate_results_rest(
                    nc_list, component, blocks=5, top=top_choice, workdir=win_dir
                )

            try:
                _gen("full")
            except Exception:
                _gen("vac")

            with open(win_dir / "restraints.dat", "r") as fin:
                lines = [ln for ln in fin if (ln and ln[0] not in "#@")]
            val = np.zeros((len(lines), num_rest), dtype=float)
            for n, line in enumerate(lines):
                cols = line.split()
                for r in range(num_rest):
                    val[n, r] = float(cols[r + 1])

            # Drop early frames if requested (convert steps -> frame index)
            start_idx = max(0, int(analysis_start_step))
            if analysis_start_step > 0 and ntwx > 0:
                start_idx = max(
                    0, analysis_start_step // ntwx
                )
            if start_idx > 0:
                logger.debug(
                    f"[RESTMBAR] {component}{win_i:02d} dropping first "
                    f"{start_idx} frames (analysis_start_step="
                    f"{analysis_start_step}, ntwx={ntwx})"
                )
                val = val[start_idx:]
            if len(val) == 0:
                raise ValueError(
                    f"No trajectory frames remain for {component}{win_i:02d} "
                    f"after analysis_start_step={analysis_start_step}."
                )
            if ntwx > 0:
                frame_steps = (
                    np.arange(start_idx + 1, start_idx + len(val) + 1, dtype=float)
                    * ntwx
                )
                mbar_time = (frame_steps - analysis_start_step) * dt
            else:
                mbar_time = np.arange(len(val), dtype=float)
        else:
            val, mbar_time = cmass_data

        torsions = np.asarray(rty) == "t"
        Upot = np.zeros((num_win, len(val)), dtype=float)
        for w in range(num_win):
            delta = val - req[w]
            # A configuration must be evaluated relative to each target state.
            delta[:, torsions] = (delta[:, torsions] + 180.0) % 360.0 - 180.0
            if component == "u":
                Upot[w] = rfc[w, 0] * delta[:, 0] ** 2 / kT
            else:
                Upot[w] = np.sum(rfc[w] * delta**2, axis=1) / kT

        # Pack like alchemlyb (time,lambdas) MultiIndex
        win_i_list = np.arange(num_win, dtype=np.float64)
        clambda = float(win_i)

        mbar_df = pd.DataFrame(
            Upot,
            index=np.array(win_i_list, dtype=np.float64),
            columns=pd.MultiIndex.from_arrays(
                [mbar_time, np.repeat(clambda, len(mbar_time))],
                names=["time", "lambdas"],
            ),
        ).T
        return mbar_df


class BoreschAnalysis(FEAnalysisBase):
    def __init__(self, disangfile, k_r, k_a, temperature, restraint_tag=None):
        """
        Initialize the Boresch analysis with the disang file and parameters.

        Parameters
        ----------
        disangfile : str
            The path to the disang file containing the anchor atoms.
        k_r : float
            Legacy positional argument. DISANG supplies the sampled force constants.
        k_a : float
            Legacy positional argument for the angular force constant.
        temperature : float
            The temperature in Kelvin for the analysis.
        restraint_tag : str, optional
            Select a tagged Boresch block such as ``Lig_TR_REF`` or
            ``Lig_TR_ALT``. When omitted, the legacy ``#Lig_TR`` match is used.
        """
        super().__init__()
        self.disangfile = disangfile
        self.k_r = k_r
        self.k_a = k_a
        self.temperature = temperature
        self.restraint_tag = restraint_tag

    def run_analysis(self):
        tag = (self.restraint_tag or "Lig_TR").lstrip("#")
        values, forces, _ = _external_restraint_spec(Path(self.disangfile), tag, self.temperature)
        if len(values) != 6:
            raise ValueError(f"Expected six Boresch terms tagged #{tag} in {self.disangfile}")
        self.results["fe"] = self.fe_int(*values, forces[0], forces[1:], self.temperature)
        self.results["fe_error"] = 0.0

    def plot_convergence(self, ax=None, **kwargs):
        """
        no convergence for analytical results
        """
        pass

    @staticmethod
    def fe_int(r1_0, a1_0, t1_0, a2_0, t2_0, t3_0, k_r, k_a, temperature):
        """Standard-state release free energy in BATTER's Amber convention."""
        return _external_restraint_release(
            [r1_0, a1_0, t1_0, a2_0, t2_0, t3_0], k_r, k_a, temperature
        )


class ReducedExternalRestraintAnalysis(FEAnalysisBase):
    def __init__(self, disangfile, k_r, k_a, temperature, restraint_tag="Lig_TR"):
        """Analytical correction for reduced external restraints.

        This covers ligands with too few atoms for a full Boresch frame:
        three terms restrain a point ligand in spherical coordinates and five
        terms restrain a two-anchor ligand with the irrelevant axial rotation
        omitted.
        """
        super().__init__()
        self.disangfile = disangfile
        self.k_r = k_r
        self.k_a = k_a
        self.temperature = temperature
        self.restraint_tag = restraint_tag

    def run_analysis(self):
        tag = self.restraint_tag.lstrip("#")
        values, forces, _ = _external_restraint_spec(Path(self.disangfile), tag, self.temperature)
        self.results["fe"] = self.fe_int(values, forces[0], forces[1:], self.temperature)
        self.results["fe_error"] = 0.0

    def plot_convergence(self, ax=None, **kwargs):
        pass

    @staticmethod
    def fe_int(values, k_r, k_a, temperature):
        if len(values) not in {3, 5}:
            raise ValueError("Reduced external restraint correction requires 3 or 5 values.")
        return _external_restraint_release(values, k_r, k_a, temperature)


def _ion_guard_observation(mdout: Path):
    """Compare the sampled NMR inventory with the retained per-window DISANG."""
    header = []
    with mdout.open(errors="replace") as stream:
        for n, line in enumerate(stream):
            if n >= 4096 or "4.  RESULTS" in line or line.startswith("MBAR Energy analysis"):
                break
            header.append(line)
    header = "".join(header)
    match = re.search(r"Restraints will be read from file:\s*(\S+)", header, re.I)
    recorded = Path(match[1]) if match else Path("disang.rest")
    disang = mdout.parent / recorded
    if not disang.is_file() and recorded.parent.name in {mdout.parent.name, f"{mdout.parent.parent.name}-1"}:
        # Group input paths can be relative to the component directory. Resolve
        # the same window basename when a historical run has been moved.
        disang = mdout.parent.parent / recorded.parent.name / recorded.name
    observed_count = re.search(r"Number of restraints read\s*=\s*(\d+)", header, re.I)
    reported_walls = "ion guard lower-wall restraints" in header.lower()
    if not disang.is_file():
        return {"enabled": True, "terms": None} if reported_walls else None
    contents = disang.read_text()
    external_lines = [line for line in contents.splitlines() if re.search(r"#Lig_TR(?:_REF|_ALT)?\s*$", line)]
    controls = re.sub(r"[!#].*", "", header)
    modes = re.findall(r"\bnmropt\s*=\s*(\d+)", controls, re.I)
    if external_lines and modes and int(modes[-1]) == 0:
        raise ValueError(f"{mdout}: external restraint in {disang} was disabled by nmropt=0.")
    default = mdout.parent / "disang.rest"
    if match and disang.resolve() != default.resolve() and default.is_file():
        local_lines = [line for line in default.read_text().splitlines() if re.search(r"#Lig_TR(?:_REF|_ALT)?\s*$", line)]
        # The final release is calculated from the regular production DISANG.
        # An explicit redirection must use the same external restraint.
        if [(_parse_amber_rst_line(l), l.split()[-1]) for l in external_lines] != [
            (_parse_amber_rst_line(l), l.split()[-1]) for l in local_lines
        ]:
            raise ValueError(f"{mdout}: sampled external restraints in {disang} differ from {default}.")
    count = len(re.findall(r"(?im)^\s*&rst\b", contents))
    if observed_count and int(observed_count[1]) != count:
        raise ValueError(f"{mdout}: Amber read {observed_count[1]} restraints, but {disang} contains {count}.")
    terms = []
    for line in contents.splitlines():
        if line.split()[-1:] != ["#Ion_Guard"]:
            continue
        fields = _parse_amber_rst_line(line)
        atoms = tuple(sorted(int(n) for n in fields["iat"].split(",") if n.strip()))
        values = tuple(_parse_amber_rst_float(fields, k, line) for k in ("r1", "r2", "r3", "r4", "rk2", "rk3"))
        terms.append((atoms, values))
    if reported_walls and not terms:
        raise ValueError(f"{mdout}: sampled ion-guard walls are missing from {disang}.")
    return {"enabled": bool(terms), "terms": sorted(terms)}


def _check_ion_guard_observations(observations):
    first = {}
    reference_terms = None
    for path, obs in observations:
        if obs is None:
            first.setdefault("unverified", path)
            continue
        mode = "guarded" if obs["enabled"] else "free"
        first.setdefault(mode, path)
        if {"guarded", "free"}.issubset(first):
            raise ValueError(f"Inconsistent ion-guard Hamiltonians in sampled windows: {first}.")
        if obs["terms"] is not None:
            if reference_terms is not None and obs["terms"] != reference_terms:
                raise ValueError(f"Sampled ion-guard wall atoms, distances, or strengths disagree in {path}.")
            reference_terms = obs["terms"]
    return first


def _external_restraint_spec(path: Path, tag: str, temperature: float):
    """Read the generated Amber external restraint at the decoupled endpoint."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("External restraint temperature must be positive.")
    lines = [line for line in path.read_text().splitlines() if line.split()[-1:] == [f"#{tag}"]]
    if len(lines) not in {3, 5, 6}:
        raise ValueError(f"Expected exactly 3, 5, or 6 external restraint terms tagged #{tag} in {path}; found {len(lines)}.")
    forces, values, atoms = [], [], []
    for line, order in zip(lines, (2, 3, 4, 3, 4, 4)):
        fields = _parse_amber_rst_line(line)
        if any(float(fields.get(key, "0")) != 0.0 for key in ("ifvari", "ialtd", "ir6")):
            raise ValueError(f"Unsupported external restraint potential for #{tag} in {path}: {line}")
        ids = tuple(int(i) for i in fields.get("iat", "").split(",") if i.strip())
        r1, target, r3, r4, k, k3 = [
            _parse_amber_rst_float(fields, key, line) for key in ("r1", "r2", "r3", "r4", "rk2", "rk3")
        ]
        if (len(ids) != order or len(set(ids)) != order or min(ids) <= 0
                or not all(math.isfinite(x) for x in (r1, target, r3, r4, k, k3))
                or k <= 0 or k != k3 or target != r3):
            raise ValueError(f"Invalid or non-harmonic #{tag} endpoint restraint in {path}: {line}")
        if order == 2:
            # BATTER's harmonic radial potential has an outer linear tail at 999 Å.
            tail = (r4 - target) * math.sqrt(k / (1.987204118e-3 * temperature))
            if not (r1 <= 0 < target < r4 and tail >= 10):
                raise ValueError(f"Unsupported radial restraint in {path}: {line}")
        elif order == 3 and not (0 < target < 180 and r1 <= 0 and r4 >= 180):
            raise ValueError(f"Invalid polar angle restraint in {path}: {line}")
        elif order == 4 and (r1 > target - 180 + 0.0002 or r4 < target + 180 - 0.0002):
            raise ValueError(f"Unsupported wrapped torsional restraint in {path}: {line}")
        atoms.append(ids)
        values.append(target)
        forces.append(k)
    # Generated Boresch/point/axial frames share a connected set of anchors.
    # Distances, bends and dihedrals may each have their full atom order reversed.
    for p, l in (atoms[0], atoms[0][::-1]):
        p2 = next((i for i in atoms[1] if i not in (p, l)), None)
        p3 = next((i for i in atoms[2] if i not in (p, l, p2)), None)
        l2 = next((i for i in atoms[3] if i not in (p, l)), None) if len(atoms) >= 5 else None
        l3 = next((i for i in atoms[5] if i not in (p, l, l2)), None) if len(atoms) == 6 else None
        expected = [(p,l), (p2,p,l), (p3,p2,p,l), (p,l,l2), (p2,p,l,l2), (p,l,l2,l3)]
        if (len(set().union(*atoms)) == {3: 4, 5: 5, 6: 6}[len(atoms)]
                and all(ids == term or ids[::-1] == term for ids, term in zip(atoms, expected))):
            break
    else:
        raise ValueError(f"Disconnected external restraint frame for #{tag} in {path}")
    return values, forces, atoms


def _external_restraint_release(values, k_r, k_a, temperature):
    """Integrate the restrained translational and orientational volume in Å³."""
    kT = 1.987204118e-3 * temperature  # kcal/mol
    angular_forces = np.broadcast_to(k_a, (len(values) - 1,))
    if not all(math.isfinite(v) and v > 0 for v in (k_r, kT, *angular_forces)):
        raise ValueError("External restraint force constants and temperature must be positive.")

    # Integral from zero to infinity of r² exp[-a (r-r0)²].
    a = k_r / kT
    r0 = values[0]
    radial = (
        math.sqrt(math.pi / a) * (1.0 + math.erf(math.sqrt(a) * r0))
        * (r0**2 + 0.5 / a) / 2.0
        + r0 * math.exp(-a * r0**2) / (2.0 * a)
    )

    # The periodic harmonic displacement spans [-π, π] for any target torsion.
    # Integrating against the wrapped absolute angle would introduce a spurious
    # negative interval where the angle jumps by 2π.
    theta = np.linspace(0, np.pi, 62833)
    volume = radial
    for i, (angle, force) in enumerate(zip(values[1:], angular_forces), 1):
        b = force / kT
        if i in (1, 3):
            boltzmann = np.exp(-b * (theta - np.radians(angle)) ** 2)
            volume *= _trapezoid(np.sin(theta) * boltzmann, theta)
        else:
            volume *= math.sqrt(math.pi / b) * math.erf(math.pi * math.sqrt(b))

    # Point, two-anchor, and full Boresch frames span 0, 2, and 3 rotations.
    free_orientation = {3: 1.0, 5: 4.0 * np.pi, 6: 8.0 * np.pi**2}
    return kT * np.log(volume / (1660.0 * free_orientation[len(values)]))


def _disang_has_restraint_tag(disangfile: str | Path, tag: str) -> bool:
    return _disang_restraint_tag_count(disangfile, tag) > 0


def _disang_restraint_tag_count(disangfile: str | Path, tag: str) -> int:
    needle = f"#{tag.lstrip('#')}"
    try:
        with open(disangfile, "r") as f_in:
            return sum(1 for line in f_in if (line.split() or [""])[-1] == needle)
    except FileNotFoundError:
        return 0


def _disang_has_complete_boresch_block(disangfile: str | Path, tag: str) -> bool:
    return _disang_restraint_tag_count(disangfile, tag) >= 6


def generate_results_rest(
    md_sim_files: List[str],
    comp: str,
    blocks: int = 5,
    top: str = "full",
    workdir: str | Path | None = None,
) -> None:
    """
    Build a cpptraj input on the fly using 'restraints.in' template in cwd,
    swapping the topology to ../{comp}-1/{top}.prmtop and appending trajins.
    """
    work_path = Path.cwd() if workdir is None else Path(workdir)
    with open(work_path / "restraints.in", "r") as f:
        lines = f.readlines()

    # drop any existing trajin lines
    lines = [ln for ln in lines if "trajin" not in ln]

    # replace the parm line
    parm_idx = None
    for i, ln in enumerate(lines):
        if "parm " in ln:
            parm_idx = i
            break
    if parm_idx is None:
        raise ValueError("restraints.in missing a 'parm' line.")

    lines[parm_idx] = re.sub(
        r"parm\s+(\S+)", f"parm ../{comp}-1/{top}.prmtop", lines[parm_idx]
    )

    with open(work_path / "restraints_curr.in", "w") as f:
        f.writelines(lines[: parm_idx + 1])
        for mdin in md_sim_files:
            f.write(f"trajin {mdin}\n")
        f.writelines(lines[parm_idx + 1 :])

    run_with_log(
        f"{cpptraj} -i restraints_curr.in > restraints.log 2>&1",
        working_dir=work_path,
    )


# ---- lig wrapper ------------------------------------------------------------


def analyze_lig_task(
    lig_path: str,
    lig: str,
    components: List[str],
    rest: Tuple[float, float, float, float, float],
    temperature: float,
    water_model: str,
    component_windows_dict: Dict[str, List[int]],
    rocklin_correction: bool = False,
    analysis_start_step: int = 0,
    detect_equil: bool = True,
    raise_on_error: bool = True,
    mol: str = "LIG",
    n_workers: int = 4,
    n_bootstraps: int = DEFAULT_N_BOOTSTRAPS,
    dt: float = 0.0,
    ntwx: int = 0,
    membrane: bool = False,
    dec_method: str | None = None,
    mobile_ions: tuple[str, str] = ("Na+", "Cl-"),
    fe_type: str | None = None,
):
    """
    Analyze one lig under lig_path for the requested components.
    """
    os.makedirs(f"{lig_path}/Results", exist_ok=True)

    results_entries: List[str] = []
    LEN_FE_TIMESERIES = 10
    solvent_legs = {}
    receptor_com_legs = {}
    rocklin_legs = {}

    fe_timeseries = {}
    fe_timeseries_backward = {}
    restraint_provenance = {}
    try:
        if not components or len(set(components)) != len(components):
            raise ValueError(f"Expected distinct nonempty free-energy components, got {components}.")
        unsupported = set(components) - COMPONENT_DIRECTION_DICT.keys()
        if unsupported:
            raise ValueError(f"No reported thermodynamic direction for components {sorted(unsupported)}.")
        fe_values: List[float] = []
        fe_stds: List[float] = []

        def _add_external_restraint_contribution(*, boresch_label, reduced_label, disangfile,
                                                 restraint_tag="Lig_TR", required=False):
            seed = Path(disangfile)
            comp = seed.parent.parent.name
            windows = component_windows_dict[comp]
            production = [seed.parent.parent / f"{comp}{i:02d}" / "disang.rest" for i in windows]
            # Normal runs link production windows to the common file. Some archives retain
            # independent copies. Every available production specification must agree.
            files = list(dict.fromkeys(p.resolve() for p in production if p.is_file()))
            if not files and seed.is_file():
                files = [seed.resolve()]
            if not required and not any(_disang_has_restraint_tag(f, restraint_tag) for f in files):
                return
            if not files:
                raise FileNotFoundError(f"Missing external restraint file for {comp}: {seed}")
            specs = [_external_restraint_spec(f, restraint_tag, temperature) for f in files]
            values, forces, atoms = specs[0]
            if any(spec != specs[0] for spec in specs[1:]):
                raise ValueError(f"Production windows disagree on the external restraint #{restraint_tag} for {comp}.")
            label = boresch_label if len(values) == 6 else reduced_label
            if len(values) == 6:
                release = BoreschAnalysis.fe_int(*values, forces[0], forces[1:], temperature)
            else:
                release = ReducedExternalRestraintAnalysis.fe_int(values, forces[0], forces[1:], temperature)
            direction = COMPONENT_DIRECTION_DICT[label]
            fe_values.append(direction * release)
            fe_stds.append(0.0)
            fe_timeseries[label] = np.array([release, 0.0])
            fe_timeseries_backward[label] = fe_timeseries[label]
            results_entries.append(f"{label}\t{direction * release:.2f}\t0.00")
            restraint_provenance[label] = {
                "component": comp, "tag": restraint_tag, "atoms": atoms, "centers": values,
                "amber_force_constants": forces, "standard_volume_A3": 1660.0,
                "release_kcal_mol": release, "signed_kcal_mol": direction * release,
            }

        if rocklin_correction:
            from .rocklin import component_charging_correction

            if membrane:
                raise ValueError("Rocklin correction is unsupported for membrane simulations.")
            charge_legs = [c for c in components if c in {"z", "y", "e", "f"}]
            if not charge_legs or (
                dec_method == "sdr" and any(c != "y" for c in charge_legs)
            ):
                raise ValueError("Rocklin requires an aqueous net-charge-changing ligand decoupling leg.")
            for comp in charge_legs:
                leg = component_charging_correction(
                    lig_path, comp, mol, temperature, water_model, mobile_ions=mobile_ions
                )
                # rocklinc corrects charging. Amber samples decoupling in every charge leg.
                leg["contribution_kcal_mol"] = (
                    -COMPONENT_DIRECTION_DICT[comp] * leg["charging_kcal_mol"]
                )
                rocklin_legs[comp] = leg
            if len({leg["ligand_charge_e"] for leg in rocklin_legs.values()}) > 1:
                raise ValueError("The complex and solvent Rocklin endpoints have different ligand charges.")

        # Analytical Boresch (if present)
        if "v" in components:
            boresch_file = f"{lig_path}/v/v-1/disang.rest"
        elif "o" in components:
            boresch_file = f"{lig_path}/o/o-1/disang.rest"
        elif "z" in components:
            boresch_file = f"{lig_path}/z/z-1/disang.rest"
        else:
            boresch_file = None

        if boresch_file:
            _add_external_restraint_contribution(
                boresch_label="Boresch",
                reduced_label="Reduced_TR",
                disangfile=boresch_file,
                restraint_tag="Lig_TR",
                required="z" in components,
            )

        septop_boresch_file = Path(lig_path) / "x" / "x-1" / "disang.rest"
        if "x" in components:
            _add_external_restraint_contribution(
                boresch_label="Boresch_REF",
                reduced_label="Reduced_TR_REF",
                disangfile=septop_boresch_file,
                restraint_tag="Lig_TR_REF",
                required=fe_type == "relative_septop",
            )
            _add_external_restraint_contribution(
                boresch_label="Boresch_ALT",
                reduced_label="Reduced_TR_ALT",
                disangfile=septop_boresch_file,
                restraint_tag="Lig_TR_ALT",
                required=fe_type == "relative_septop",
            )

            pair_terms = [term for term in restraint_provenance.values() if term["component"] == "x"]
            if len(pair_terms) == 1:
                raise ValueError("A separated-topology cycle requires both REF and ALT external restraint blocks.")

        for comp in components:
            windows = component_windows_dict[comp]

            # skip 'n' if no conformational restraints are applied
            if comp == "n" and rest[1] == 0 and rest[4] == 0:
                logger.debug("Skipping 'n' (no conformational restraints).")
                continue

            logger.debug(
                f"[analyze_lig] {lig} comp={comp} windows={windows} "
                f"analysis_start_step={analysis_start_step}, "
                f"detect_equil={detect_equil}, n_bootstraps={n_bootstraps}, "
                f"dt={dt}, ntwx={ntwx}"
            )

            if comp in COMPONENTS_DICT["dd"]:
                ana = MBARAnalysis(
                    lig_folder=lig_path,
                    component=comp,
                    windows=windows,
                    temperature=temperature,
                    analysis_start_step=analysis_start_step,
                    detect_equil=detect_equil,
                    n_bootstraps=n_bootstraps,
                    load=False,
                    n_jobs=n_workers,
                    dt=dt,
                    ntwx=ntwx,
                )
                # Check both solvent legs before combining or publishing a total.
                if comp in {"f", "w"}:
                    ana.get_mbar_data()
                    solvent_legs[comp] = ana.results["dd_solvent_restraint_evidence"]
                    _combine_dd_solvent_evidence(solvent_legs.values())
                ana.run_analysis()
                if comp in BINDING_RECEPTOR_COMPONENTS and "receptor_com_evidence" in ana.results:
                    receptor_com_legs[comp] = ana.results["receptor_com_evidence"]
                    # Across legs the numbering can change with the topology.
                    # Distinct restraint strengths or well geometry still prove
                    # that the receptor ensembles do not close this binding cycle.
                    signatures = {
                        (r["force"], tuple(r.get("anchors", ())), r.get("implementation"))
                        for e in receptor_com_legs.values() if (r := e.get("restraint")) is not None
                    }
                    if len(signatures) > 1:
                        raise ValueError(f"Different receptor COM Hamiltonians across binding legs {list(receptor_com_legs)}.")
                ana.plot_convergence(
                    save_path=f"{lig_path}/Results/{comp}_convergence.png",
                    title=f"Convergence for {comp} {mol}",
                )
                fe_values.append(COMPONENT_DIRECTION_DICT[comp] * ana.results["fe"])
                fe_stds.append(ana.results["fe_error"])
                fe_timeseries[comp] = ana.results["fe_timeseries"]
                fe_timeseries_backward[comp] = ana.results.get(
                    "fe_timeseries_backward", ana.results["fe_timeseries"]
                )
                results_entries.append(
                    f"{comp}\t{COMPONENT_DIRECTION_DICT[comp]*ana.results['fe']:.2f}\t{ana.results['fe_error']:.2f}"
                )

            elif comp in COMPONENTS_DICT["rest"]:
                ana = RESTMBARAnalysis(
                    lig_folder=lig_path,
                    component=comp,
                    windows=windows,
                    temperature=temperature,
                    analysis_start_step=analysis_start_step,
                    detect_equil=detect_equil,
                    n_bootstraps=n_bootstraps,
                    load=False,
                    n_jobs=n_workers,
                    dt=dt,
                    ntwx=ntwx,
                )
                ana.run_analysis()
                ana.plot_convergence(
                    save_path=f"{lig_path}/Results/{comp}_convergence.png",
                    title=f"Convergence for {comp} {mol}",
                )
                fe_values.append(COMPONENT_DIRECTION_DICT[comp] * ana.results["fe"])
                fe_stds.append(ana.results["fe_error"])
                fe_timeseries[comp] = ana.results["fe_timeseries"]
                fe_timeseries_backward[comp] = ana.results.get(
                    "fe_timeseries_backward", ana.results["fe_timeseries"]
                )
                results_entries.append(
                    f"{comp}\t{COMPONENT_DIRECTION_DICT[comp]*ana.results['fe']:.2f}\t{ana.results['fe_error']:.2f}"
                )

        logger.debug(f"[analyze_lig] {lig} combining components for total FE")
        logger.debug(f"  component FE values: {fe_values}")
        logger.debug(f"  component FE stds:   {fe_stds}")
        # total FE and timeseries (sum in quadrature for std)
        fe_value = float(np.sum(fe_values)) if fe_values else float("nan")
        fe_std = (
            float(np.sqrt(np.sum(np.array(fe_stds) ** 2))) if fe_stds else float("nan")
        )

        if not math.isfinite(fe_value) or not math.isfinite(fe_std) or any(e < 0 for e in fe_stds):
            raise ValueError("Missing or nonfinite component estimate or uncertainty; cannot report a cycle total.")
        fe_ts_val = np.zeros(LEN_FE_TIMESERIES, dtype=float)
        fe_ts_err2 = np.zeros(LEN_FE_TIMESERIES, dtype=float)
        for comp, ts in fe_timeseries.items():
            direction = COMPONENT_DIRECTION_DICT.get(comp, +1)
            if ts.ndim == 1:
                fe_ts_val += float(ts[0]) * direction
            else:
                # assume Nx2 (value, stderr)
                n = min(LEN_FE_TIMESERIES, ts.shape[0])
                fe_ts_val[:n] += ts[:n, 0] * direction
                fe_ts_err2[:n] += ts[:n, 1] ** 2
                fe_ts_val[n:] = np.nan
                fe_ts_err2[n:] = np.nan
        fe_ts_err = np.sqrt(fe_ts_err2)

        fe_ts_backward_val = np.zeros(LEN_FE_TIMESERIES, dtype=float)
        fe_ts_backward_err2 = np.zeros(LEN_FE_TIMESERIES, dtype=float)
        for comp, ts in fe_timeseries_backward.items():
            direction = COMPONENT_DIRECTION_DICT.get(comp, +1)
            if ts.ndim == 1:
                fe_ts_backward_val += float(ts[0]) * direction
            else:
                n = min(LEN_FE_TIMESERIES, ts.shape[0])
                fe_ts_backward_val[:n] += ts[:n, 0] * direction
                fe_ts_backward_err2[:n] += ts[:n, 1] ** 2
                fe_ts_backward_val[n:] = np.nan
                fe_ts_backward_err2[n:] = np.nan
        fe_ts_backward_err = np.sqrt(fe_ts_backward_err2)

        if rocklin_legs:
            corr = sum(leg["contribution_kcal_mol"] for leg in rocklin_legs.values())
            fe_value += corr
            fe_ts_val += corr
            fe_ts_backward_val += corr
            results_entries.append(f"Rocklin\t{corr:.2f}\t0.00")

    except Exception as e:
        logger.error(f"Error during FE analysis for {lig}: {e}")
        from batter.orchestrate.results_io import archive_rejected_total
        archive_rejected_total(Path(lig_path), e)
        if raise_on_error:
            raise
        return

    results_entries.append(f"Total\t{fe_value:.2f}\t{fe_std:.2f}")
    with open(f"{lig_path}/Results/Results.dat", "w") as f:
        f.write("\n".join(results_entries))

    def _timeseries_json_value(ts: np.ndarray) -> list:
        arr = np.asarray(ts, dtype=float)
        return arr.tolist()

    component_timeseries = {
        comp: {
            "direction_to_total": COMPONENT_DIRECTION_DICT[comp],
            "fe_timeseries": _timeseries_json_value(ts),
            "fe_timeseries_backward": _timeseries_json_value(
                fe_timeseries_backward.get(comp, ts)
            ),
        }
        for comp, ts in fe_timeseries.items()
    }

    observable = "configured_cycle_total"
    if components == ["x"]:
        observable = "relative_binding_ALT_minus_REF"
    elif "d" in components:
        observable = "pose_restrained_transfer"
    elif "z" in components:
        observable = "standard_binding_for_sampled_ensemble"
    with open(f"{lig_path}/Results/fe_timeseries.json", "w") as f:
        json.dump(
            _json_safe({
                "total_dG": fe_value, "total_se": fe_std, "temperature_K": temperature,
                "observable": observable, "energy_unit": "kcal/mol",
                "fe_type": fe_type, "dec_method": dec_method,
                "fe_value": fe_ts_val.tolist(),
                "fe_std": fe_ts_err.tolist(),
                "backward_fe_value": fe_ts_backward_val.tolist(),
                "backward_fe_std": fe_ts_backward_err.tolist(),
                "components": component_timeseries,
                "external_restraints": restraint_provenance,
                **({"receptor_com": receptor_com_legs} if receptor_com_legs else {}),
                **({"rocklin": rocklin_legs} if rocklin_legs else {}),
                **({"dd_solvent_restraint_evidence": solvent_legs} if solvent_legs else {}),
            }),
            f,
            indent=2,
        )

    sns.set(style="whitegrid")

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(1, LEN_FE_TIMESERIES + 1) / LEN_FE_TIMESERIES * 100.0
    ax.errorbar(x, fe_ts_val, yerr=fe_ts_err, fmt="-o", capsize=4)
    ax.axhline(fe_value, linestyle="--", label="FE value (±1 kcal/mol)")
    ax.fill_between(x, fe_value - 1.0, fe_value + 1.0, alpha=0.2)
    ax.set_xlabel("Simulation Progress (%)")
    ax.set_ylabel("Free Energy (kcal/mol)")
    ax.set_title(f"Free Energy Timeseries for {mol}")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(f"{lig_path}/Results/fe_timeseries.png", dpi=200)
    plt.close(fig)
    return
