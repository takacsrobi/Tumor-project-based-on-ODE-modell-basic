#!/usr/bin/env python3
"""Phase 2 training-data generator for the tumor-growth surrogate-model task.

The generator follows phase2_training_recipe exactly:
  * a,b,n,w,ED50 are sampled from a 2-component multivariate log-normal mixture;
  * c,k1,k2,x10 are fixed;
  * a 105-day dose schedule is sampled from spread/trend/holiday families;
  * the phase-1 ODE model is simulated day-by-day with impulsive dosing;
  * the result is saved to HDF5 (recommended) or JSONL.

Example:
    python training_data_generator.py --samples 20000 --output training_20000.h5 --seed 12345 --workers 8

Dependencies:
    pip install numpy scipy h5py
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
from scipy.integrate import solve_ivp


# ============================================================
# PROJEKT MAPPÁK ÉS ELÉRÉSI UTAK
# ============================================================
# A generátor maga a `generator` mappában van, de a projektben minden
# bemeneti eloszlástábla és minden legenerált HDF5/JSONL adathalmaz az
# `adat` mappában kap helyet. Így a kód futtatási helyétől függetlenül
# ugyanazt a közös adatmappát használja.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "adat"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# A MODELL ÉS AZ ADATGENERÁLÁS ÁLLANDÓI
# ============================================================
# Ezek az értékek a feladatban megadott receptet írják le: hány napot
# szimulálunk, mely napokon lehet dózist beadni, mely paraméterek fixek,
# illetve milyen beteg- és dóziseloszlásokból mintázunk.
DAYS = 105
DOSE_DAYS = np.array([t for t in range(DAYS) if t % 7 in (1, 4)], dtype=np.int32)
N_DOSE_DAYS = len(DOSE_DAYS)  # 30

FIXED_C = 1.8211
FIXED_K1 = 14.008
FIXED_K2 = 136.2781
FIXED_X10 = 200.0

COMPONENT_NAMES = ("sensitive", "resistant")
SCHEDULE_FAMILIES = ("spread", "trend", "holiday")
SCHEDULE_PROBABILITIES = np.array([0.4, 0.3, 0.3], dtype=float)

PARAMETER_NAMES = ("a", "b", "n", "w", "ED50", "c", "k1", "k2", "x10")
STOCHASTIC_PARAMETER_NAMES = ("a", "b", "n", "w", "ED50")
STATE_NAMES = ("x1_living_tumor", "x2_dead_tumor", "x3_central_drug", "x4_peripheral_drug")

# Fallback values copied from distribution_table.csv. By default the script
# reads the CSV instead, so the attached recipe remains the source of truth.
FALLBACK_DISTRIBUTION = {
    "sensitive": {
        "weight": 0.796296,
        "mean_log": np.array([-0.862691, 2.65832, -4.15888, -2.47898, 0.761602]),
        "sd_log": np.array([0.266053, 0.351067, 0.367834, 0.0595164, 0.0232945]),
        "corr": np.array([
            [1, 0.579397, -0.262767, 0.146379, -0.184285],
            [0.579397, 1, -0.372054, 0.497843, -0.482736],
            [-0.262767, -0.372054, 1, -0.41131, 0.638511],
            [0.146379, 0.497843, -0.41131, 1, -0.37478],
            [-0.184285, -0.482736, 0.638511, -0.37478, 1],
        ], dtype=float),
    },
    "resistant": {
        "weight": 0.203704,
        "mean_log": np.array([-0.625049, 2.02786, -4.24074, -2.43498, 0.741089]),
        "sd_log": np.array([0.16521, 0.203416, 0.164279, 0.0700889, 0.0523821]),
        "corr": np.array([
            [1, 0.625048, 0.100324, 0.204153, -0.406587],
            [0.625048, 1, -0.132479, -0.386716, 0.0317871],
            [0.100324, -0.132479, 1, 0.144013, -0.0330698],
            [0.204153, -0.386716, 0.144013, 1, -0.585815],
            [-0.406587, 0.0317871, -0.0330698, -0.585815, 1],
        ], dtype=float),
    },
}


# ============================================================
# ELOSZLÁSOK BETÖLTÉSE ÉS A BETEGPARAMÉTEREK MINTÁZÁSA
# ============================================================
# A DistributionSpec egy helyen tartja a két betegcsoport súlyait,
# logaritmikus átlagait és kovarianciamátrixait. A következő függvények
# ebből állítják elő egy virtuális beteg a,b,n,w,ED50 paramétereit.
@dataclass(frozen=True)
class DistributionSpec:
    weights: np.ndarray       # shape (2,)
    mean_log: np.ndarray      # shape (2,5)
    cov: np.ndarray           # shape (2,5,5)


def load_distribution_table(csv_path: Path | None) -> DistributionSpec:
    """Load the two multivariate log-normal components from distribution_table.csv.

    The recipe defines covariance by
        cov_ij = sd_i * sd_j * corr_ij.
    """
    if csv_path is None or not csv_path.exists():
        weights = np.array([FALLBACK_DISTRIBUTION[n]["weight"] for n in COMPONENT_NAMES], dtype=float)
        mean_log = np.stack([FALLBACK_DISTRIBUTION[n]["mean_log"] for n in COMPONENT_NAMES])
        covs = []
        for name in COMPONENT_NAMES:
            sd = FALLBACK_DISTRIBUTION[name]["sd_log"]
            corr = FALLBACK_DISTRIBUTION[name]["corr"]
            covs.append(np.outer(sd, sd) * corr)
        return DistributionSpec(weights=weights / weights.sum(), mean_log=mean_log, cov=np.stack(covs))

    import csv

    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    weights = []
    means = []
    covs = []

    for component in COMPONENT_NAMES:
        comp_rows = [r for r in rows if r["component"] == component]
        by_parameter = {r["parameter"]: r for r in comp_rows}
        ordered = [by_parameter[p] for p in STOCHASTIC_PARAMETER_NAMES]

        weight = float(ordered[0]["weight"])
        mean = np.array([float(r["mean_log"]) for r in ordered], dtype=float)
        sd = np.array([float(r["sd_log"]) for r in ordered], dtype=float)
        corr = np.array([
            [float(row[f"corr_{col}"]) for col in STOCHASTIC_PARAMETER_NAMES]
            for row in ordered
        ], dtype=float)
        cov = np.outer(sd, sd) * corr

        # Basic sanity checks: covariance must be symmetric and non-negative semidefinite.
        if not np.allclose(cov, cov.T, atol=1e-12):
            raise ValueError(f"Covariance matrix of component {component!r} is not symmetric.")
        if np.linalg.eigvalsh(cov).min() < -1e-10:
            raise ValueError(f"Covariance matrix of component {component!r} is not positive semidefinite.")

        weights.append(weight)
        means.append(mean)
        covs.append(cov)

    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    return DistributionSpec(weights=weights, mean_log=np.stack(means), cov=np.stack(covs))


def sample_parameters(rng: np.random.Generator, spec: DistributionSpec):
    """Sample one virtual mouse's model parameters."""
    component = int(rng.choice(2, p=spec.weights))
    z = rng.multivariate_normal(spec.mean_log[component], spec.cov[component])
    a, b, n, w, ED50 = np.exp(z)

    parameters = np.array([
        a, b, n, w, ED50,
        FIXED_C, FIXED_K1, FIXED_K2, FIXED_X10,
    ], dtype=np.float64)
    return component, parameters


# ============================================================
# ÁLTALÁNOS DÓZISTERV GENERÁLÁSA
# ============================================================
# A dózisterv 105 napra készül, de csak a receptben engedélyezett 30
# napon lehet nem nulla dózis. A három család (spread/trend/holiday)
# eltérő alakú kezeléseket hoz létre, miközben a 8 mg/kg felső korlátot
# minden esetben betartjuk.
def sample_dose_schedule(rng: np.random.Generator):
    """Sample one 105-day dose schedule exactly as described in the recipe."""
    family = int(rng.choice(3, p=SCHEDULE_PROBABILITIES))
    total = float(rng.uniform(12.0, 32.0))

    if SCHEDULE_FAMILIES[family] == "trend":
        slope = float(rng.uniform(-3.0, 3.0))
        weights = np.exp(
            slope * np.arange(N_DOSE_DAYS) / (N_DOSE_DAYS - 1)
            + rng.normal(0.0, 0.3, N_DOSE_DAYS)
        )
    else:
        alpha = math.exp(float(rng.uniform(math.log(1.0), math.log(10.0))))
        weights = rng.dirichlet(np.full(N_DOSE_DAYS, alpha))

        if SCHEDULE_FAMILIES[family] == "holiday":
            L = int(rng.integers(2, 5))
            j = int(rng.integers(2, N_DOSE_DAYS - L))
            weights[j:j + L] = 0.0

    weights = weights / weights.sum()

    # Apply the 8 mg/kg cap and repeatedly redistribute the excess over
    # still-uncapped dosing days in proportion to their original weights.
    dosing_day_values = np.zeros(N_DOSE_DAYS, dtype=np.float64)
    free = weights > 0
    rest = total

    while rest > 1e-12 and free.any():
        denom = (weights * free).sum()
        if denom <= 0:
            break
        share = rest * weights * free / denom
        over = share > (8.0 - dosing_day_values)
        if not over.any():
            dosing_day_values += share
            break
        dosing_day_values[over] = 8.0
        free &= ~over
        rest = total - dosing_day_values.sum()

    doses = np.zeros(DAYS, dtype=np.float64)
    doses[DOSE_DAYS] = dosing_day_values

    # Numerical checks. These should always hold if the recipe is implemented correctly.
    if doses.max() > 8.0 + 1e-10:
        raise RuntimeError("Generated dose exceeds the 8 mg/kg cap.")
    if abs(doses.sum() - total) > 1e-8:
        raise RuntimeError("Dose redistribution did not preserve the sampled total dose.")

    return family, total, doses


# ============================================================
# SPECIÁLIS DÓZIS- ÉS GÖRBEGENERÁTOROK
# ============================================================
# Ezek a generátorok célzottan olyan ritkább lefutásokat állítanak elő,
# amelyeknél a neurális háló korábban nagyobb hibát mutatott. A generálás
# alapja továbbra is ugyanaz a betegparaméter-eloszlás és ODE-modell; csak
# a dózisterv, illetve az elfogadási feltétel változik módonként.



def make_doses_from_weights(total, weights):
    """
    Egy tetszőleges súlyvektorból elkészíti a 105 napos dózistervet.
    Az eredeti generátorhoz hasonlóan betartja a 8 mg/kg maximumot.
    """

    weights = np.asarray(weights, dtype=np.float64)

    if weights.sum() <= 0:
        raise ValueError("A dózissúlyok összege nem lehet 0.")

    weights = weights / weights.sum()

    dosing_day_values = np.zeros(N_DOSE_DAYS, dtype=np.float64)

    free = weights > 0
    rest = total

    while rest > 1e-12 and free.any():

        denom = (weights * free).sum()

        if denom <= 0:
            break

        share = rest * weights * free / denom

        over = share > (8.0 - dosing_day_values)

        if not over.any():
            dosing_day_values += share
            break

        dosing_day_values[over] = 8.0
        free &= ~over

        rest = total - dosing_day_values.sum()

    doses = np.zeros(DAYS, dtype=np.float64)

    doses[DOSE_DAYS] = dosing_day_values

    return doses


def general_generator(rng, spec):
    """
    Az eredeti generátor.
    Ugyanúgy működik, mint eddig.
    """

    component, parameters = sample_parameters(rng, spec)

    family, total_dose, doses = sample_dose_schedule(rng)

    return component, family, total_dose, parameters, doses


def u_generator(rng, spec):

    # Olyan beteget keresünk, ahol a növekedési ráta
    # nem túl alacsony.
    for _ in range(100):

        component, parameters = sample_parameters(rng, spec)

        a = parameters[0]

        if a > 0.45:
            break

    total_dose = float(
        rng.uniform(20.0, 32.0)
    )

    # Negatív slope:
    # elején nagyobb, később kisebb dózisok.
    slope = float(
        -rng.uniform(1.5, 3.5)
    )

    weights = np.exp(
        slope
        * np.arange(N_DOSE_DAYS)
        / (N_DOSE_DAYS - 1)
        + rng.normal(
            0.0,
            0.25,
            N_DOSE_DAYS
        )
    )

    doses = make_doses_from_weights(
        total_dose,
        weights
    )

    # 1 = trend család
    family = 1

    return (
        component,
        family,
        total_dose,
        parameters,
        doses
    )


def zigzag_generator(rng, spec):

    component, parameters = sample_parameters(
        rng,
        spec
    )

    total_dose = float(
        rng.uniform(20.0, 32.0)
    )

    weights = np.ones(
        N_DOSE_DAYS,
        dtype=np.float64
    )

    # Felváltva erősebb és gyengébb adagok.
    high = float(
        rng.uniform(2.0, 5.0)
    )

    low = float(
        rng.uniform(0.1, 0.5)
    )

    start = int(
        rng.integers(0, 2)
    )

    weights[start::2] *= high
    weights[1 - start::2] *= low

    # Kis véletlen zaj, hogy ne legyen teljesen szabályos.
    weights *= rng.lognormal(
        mean=0.0,
        sigma=0.2,
        size=N_DOSE_DAYS
    )

    doses = make_doses_from_weights(
        total_dose,
        weights
    )

    family = 0

    return (
        component,
        family,
        total_dose,
        parameters,
        doses
    )

def extreme_generator(rng, spec):

    component = None
    parameters = None

    for _ in range(200):

        candidate_component, candidate_parameters = (
            sample_parameters(rng, spec)
        )

        a = candidate_parameters[0]

        if (
            candidate_component == 1
            and a > 0.55
        ):
            component = candidate_component
            parameters = candidate_parameters
            break

    # Ha 200 próbából sem találtunk megfelelőt,
    # használjuk az utolsót.
    if parameters is None:
        component = candidate_component
        parameters = candidate_parameters

    total_dose = float(
        rng.uniform(12.0, 20.0)
    )

    # Általános, viszonylag szétterített adagolás.
    weights = rng.dirichlet(
        np.full(
            N_DOSE_DAYS,
            2.0
        )
    )

    doses = make_doses_from_weights(
        total_dose,
        weights
    )

    family = 0

    return (
        component,
        family,
        total_dose,
        parameters,
        doses
    )

def segmented_generator(rng, spec):

    component, parameters = sample_parameters(
        rng,
        spec
    )

    total_dose = float(
        rng.uniform(18.0, 32.0)
    )

    weights = rng.dirichlet(
        np.full(
            N_DOSE_DAYS,
            2.0
        )
    )

    # 2 vagy 3 külön kezelési szünet.
    number_of_breaks = int(
        rng.integers(2, 4)
    )

    for _ in range(number_of_breaks):

        length = int(
            rng.integers(2, 5)
        )

        start = int(
            rng.integers(
                2,
                N_DOSE_DAYS - length
            )
        )

        weights[
            start:start + length
        ] = 0.0

    doses = make_doses_from_weights(
        total_dose,
        weights
    )

    family = 2

    return (
        component,
        family,
        total_dose,
        parameters,
        doses
    )


def smooth_log_curve(volumes, window=7):

    log_volume = np.log10(
        np.maximum(volumes, 1e-3)
    )

    kernel = (
        np.ones(window)
        / window
    )

    return np.convolve(
        log_volume,
        kernel,
        mode="valid"
    )

def is_u_curve(volumes, doses):

    curve = smooth_log_curve(volumes)

    minimum_index = int(
        np.argmin(curve)
    )

    minimum_day = minimum_index + 3

    # A minimum ne legyen rögtön az elején
    # vagy a végén.
    if not 15 <= minimum_day <= 90:
        return False

    minimum_value = curve[minimum_index]

    before_peak = np.max(
        curve[:minimum_index + 1]
    )

    after_peak = np.max(
        curve[minimum_index:]
    )

    # legalább kb. háromszoros csökkenés,
    # majd legalább kb. háromszoros visszanövés
    return (
        before_peak - minimum_value > 0.45
        and
        after_peak - minimum_value > 0.45
    )

def count_turning_points(volumes):

    curve = smooth_log_curve(volumes)

    difference = np.diff(curve)

    signs = np.zeros_like(difference)

    # Nagyon apró rezgéseket nem számolunk.
    signs[difference > 0.01] = 1
    signs[difference < -0.01] = -1

    signs = signs[
        signs != 0
    ]

    if len(signs) < 2:
        return 0

    return int(
        np.sum(
            signs[1:]
            != signs[:-1]
        )
    )

def is_zigzag_curve(volumes, doses):

    return (
        count_turning_points(volumes)
        >= 3
    )

def is_extreme_curve(volumes, doses):

    return (
        np.max(volumes)
        >= 1e8
    )

def is_segmented_curve(volumes, doses):
    return True

def accept_all(volumes, doses):
    return True


# ============================================================
# GENERÁTOR MÓDOK ÖSSZERENDELÉSE
# ============================================================
# Minden módhoz egy bemenetet előállító függvény és egy görbe-elfogadási
# feltétel tartozik. Így a fő generáló ciklus ugyanaz maradhat, függetlenül
# attól, hogy általános vagy valamelyik speciális adathalmaz készül.
GENERATOR_MODES = {

    "general": (
        general_generator,
        accept_all
    ),

    "u": (
        u_generator,
        is_u_curve
    ),

    "zigzag": (
        zigzag_generator,
        is_zigzag_curve
    ),

    "extreme": (
        extreme_generator,
        is_extreme_curve
    ),

    "segmented": (
        segmented_generator,
        is_segmented_curve
    )
}




# ============================================================
# MATEMATIKAI TUMORMODELL ÉS ODE-SZIMULÁCIÓ
# ============================================================
# A következő blokk a korábban validált négyállapotú differenciálegyenlet-
# rendszert számolja. A napi dózis impulzusszerűen növeli x3-at, majd a
# DOP853 adaptív megoldó egy nappal előrelépteti a teljes rendszert.
def tumor_model(t, state, a, b, n, w, ED50, c, k1, k2):
    """The four-equation phase-1 tumor / PK-PD model."""
    x1, x2, x3, x4 = state

    # Keep the physically meaningful states non-negative; this mainly guards
    # against tiny negative values caused by numerical integration error.
    x1 = max(float(x1), 0.0)
    x2 = max(float(x2), 0.0)
    x3 = max(float(x3), 0.0)
    x4 = max(float(x4), 0.0)

    drug_effect = b * x1 * x3 / (ED50 + x3)

    dx1 = (a - n) * x1 - drug_effect
    dx2 = n * x1 + drug_effect - w * x2
    dx3 = -(c + k1) * x3 + k2 * x4
    dx4 = k1 * x3 - k2 * x4
    return [dx1, dx2, dx3, dx4]


def simulate_mouse(parameters: np.ndarray, doses: np.ndarray, rtol: float, atol: float, save_states: bool = False):
    """Simulate all 105 days with impulsive dosing.

    For each day t:
      1) add the dose to x3,
      2) record y(t)=x1+x2,
      3) integrate one day.
    """
    a, b, n, w, ED50, c, k1, k2, x10 = map(float, parameters)
    ode_params = (a, b, n, w, ED50, c, k1, k2)

    state = np.array([x10, 0.0, 0.0, 0.0], dtype=np.float64)
    volumes = np.empty(DAYS, dtype=np.float64)
    states = np.empty((DAYS, 4), dtype=np.float64) if save_states else None

    for day in range(DAYS):
        state[2] += float(doses[day])
        state = np.maximum(state, 0.0)

        volumes[day] = state[0] + state[1]
        if save_states:
            states[day] = state

        sol = solve_ivp(
            tumor_model,
            t_span=(float(day), float(day + 1)),
            y0=state,
            args=ode_params,
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"ODE integration failed on day {day}: {sol.message}")
        state = np.maximum(sol.y[:, -1], 0.0)

    return volumes, states


def _simulate_task(task):
    """Worker-friendly wrapper for multiprocessing."""
    parameters, doses, rtol, atol, save_states = task
    return simulate_mouse(parameters, doses, rtol, atol, save_states)


# ============================================================
# ADATOK MENTÉSE HDF5 / JSONL FORMÁTUMBA
# ============================================================
# A HDF5 fájl tömbösen és tömörítve tárolja a paramétereket, dózisokat és
# 105 napos kimeneti görbéket. Az append_h5 batchenként bővíti a fájlt,
# így nagy adathalmaznál sem kell mindent egyszerre memóriában tartani.
def create_h5(path: Path, save_states: bool):
    """Create an extendable HDF5 file and its datasets."""
    h5 = h5py.File(path, "w")
    str_dtype = h5py.string_dtype(encoding="utf-8")

    h5.attrs["format"] = "tumor_surrogate_training_data_v1"
    h5.attrs["days"] = DAYS
    h5.attrs["dose_days_0_based"] = DOSE_DAYS
    h5.attrs["parameter_names"] = json.dumps(PARAMETER_NAMES)
    h5.attrs["component_names"] = json.dumps(COMPONENT_NAMES)
    h5.attrs["schedule_family_names"] = json.dumps(SCHEDULE_FAMILIES)
    h5.attrs["log10_floor_mm3"] = 1e-3
    h5.attrs["survival_threshold_mm3"] = 2000.0

    h5.create_dataset("patient_id", shape=(0,), maxshape=(None,), dtype=str_dtype, chunks=True)
    h5.create_dataset("component", shape=(0,), maxshape=(None,), dtype=np.int8, chunks=True)
    h5.create_dataset("schedule_family", shape=(0,), maxshape=(None,), dtype=np.int8, chunks=True)
    h5.create_dataset("parameters", shape=(0, len(PARAMETER_NAMES)), maxshape=(None, len(PARAMETER_NAMES)), dtype=np.float64, chunks=True, compression="gzip")
    h5.create_dataset("total_dose", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=True, compression="gzip")
    h5.create_dataset("doses", shape=(0, DAYS), maxshape=(None, DAYS), dtype=np.float32, chunks=True, compression="gzip")
    h5.create_dataset("tumor_volume", shape=(0, DAYS), maxshape=(None, DAYS), dtype=np.float64, chunks=True, compression="gzip")
    h5.create_dataset("log10_tumor_volume", shape=(0, DAYS), maxshape=(None, DAYS), dtype=np.float32, chunks=True, compression="gzip")
    h5.create_dataset("survival", shape=(0,), maxshape=(None,), dtype=np.uint8, chunks=True, compression="gzip")

    if save_states:
        h5.create_dataset("states", shape=(0, DAYS, 4), maxshape=(None, DAYS, 4), dtype=np.float64, chunks=True, compression="gzip")
        h5.attrs["state_names"] = json.dumps(STATE_NAMES)

    return h5


def append_h5(h5, records, save_states: bool):
    """Append one batch of generated records to an HDF5 file."""
    if not records:
        return
    start = h5["parameters"].shape[0]
    end = start + len(records)

    for name, ds in h5.items():
        ds.resize((end,) + ds.shape[1:])

    h5["patient_id"][start:end] = [r["patient_id"] for r in records]
    h5["component"][start:end] = [r["component"] for r in records]
    h5["schedule_family"][start:end] = [r["schedule_family"] for r in records]
    h5["parameters"][start:end] = np.stack([r["parameters"] for r in records])
    h5["total_dose"][start:end] = [r["total_dose"] for r in records]
    h5["doses"][start:end] = np.stack([r["doses"] for r in records]).astype(np.float32)
    h5["tumor_volume"][start:end] = np.stack([r["tumor_volume"] for r in records])
    h5["log10_tumor_volume"][start:end] = np.stack([r["log10_tumor_volume"] for r in records]).astype(np.float32)
    h5["survival"][start:end] = [r["survival"] for r in records]
    if save_states:
        h5["states"][start:end] = np.stack([r["states"] for r in records])

    h5.flush()


def write_jsonl_record(f, record, save_states: bool):
    """Write one human-readable JSONL record."""
    p = record["parameters"]
    obj = {
        "patient_id": record["patient_id"],
        "component": COMPONENT_NAMES[record["component"]],
        "schedule_family": SCHEDULE_FAMILIES[record["schedule_family"]],
        "parameters": {name: float(value) for name, value in zip(PARAMETER_NAMES, p)},
        "total_dose": float(record["total_dose"]),
        "doses": record["doses"].tolist(),
        "tumor_volume": record["tumor_volume"].tolist(),
        "log10_tumor_volume": record["log10_tumor_volume"].tolist(),
        "survival": bool(record["survival"]),
    }
    if save_states:
        obj["states"] = record["states"].tolist()
    f.write(json.dumps(obj, separators=(",", ":")) + "\n")


# ============================================================
# TELJES ADATHALMAZ GENERÁLÁSA
# ============================================================
# Ez a fő vezérlőfüggvény: kiválasztja a generátormódot, létrehozza a
# virtuális betegeket és dózisterveket, lefuttatja az ODE-szimulációkat,
# majd az elfogadott mintákat batchenként az `adat` mappába menti.
def generate_dataset(args):
    # A distribution_table.csv-t mindig a projekt `adat` mappájából olvassuk.
    # Ha a parancssorban más fájlnevet adunk meg, annak is az `adat` mappában
    # lévő példányát használjuk; abszolút útvonal esetén az adott fájl marad.
    if args.distribution_csv:
        requested_distribution = Path(args.distribution_csv)
        distribution_path = (
            requested_distribution
            if requested_distribution.is_absolute()
            else DATA_DIR / requested_distribution.name
        )
    else:
        distribution_path = DATA_DIR / "distribution_table.csv"

    spec = load_distribution_table(distribution_path)
    rng = np.random.default_rng(args.seed)

    generator_function, accept_function = (
    GENERATOR_MODES[args.generator]
    )

    attempted = 0

    if args.max_attempts > 0:
        max_attempts = args.max_attempts
    else:
        max_attempts = args.samples * 200

    # A kimenet mindig a projekt közös `adat` mappájába kerül.
    # Csak a megadott fájlnevet vesszük át, ezért a program nem ír a
    # `generator` vagy más projektmappába generált adathalmazt.
    output = DATA_DIR / Path(args.output).name
    output.parent.mkdir(parents=True, exist_ok=True)


    if args.format == "h5":
        h5 = create_h5(output, args.save_states)
        h5.attrs["generator_mode"] = args.generator
        h5.attrs["seed"] = int(args.seed)
        h5.attrs["rtol"] = float(args.rtol)
        h5.attrs["atol"] = float(args.atol)
        h5.attrs["source_distribution_csv"] = str(distribution_path) if distribution_path else "built-in fallback copied from recipe"
        jsonl_file = None
    else:
        h5 = None
        jsonl_file = output.open("w", encoding="utf-8")

    # Import multiprocessing only if actually requested. This keeps notebooks and
    # Windows execution predictable for the common workers=1 case.
    pool = None
    if args.workers > 1:
        from multiprocessing import Pool
        pool = Pool(processes=args.workers)

    try:
        generated = 0

        while generated < args.samples:

            remaining = (
                args.samples - generated
            )

            if args.generator == "general":

                batch_n = min(
                    args.batch_size,
                    remaining
                )

            else:

                # Speciális generátornál lehetnek
                # elutasított jelöltek.
                batch_n = args.batch_size


            inputs = []
            meta = []


            for j in range(batch_n):

                (
                    component,
                    family,
                    total_dose,
                    parameters,
                    doses
                ) = generator_function(
                    rng,
                    spec
                )

                inputs.append(
                    (
                        parameters,
                        doses,
                        args.rtol,
                        args.atol,
                        args.save_states
                    )
                )

                meta.append(
                    (
                        component,
                        family,
                        total_dose,
                        parameters,
                        doses
                    )
                )


            if pool is None:

                sim_results = [
                    _simulate_task(task)
                    for task in inputs
                ]

            else:

                sim_results = pool.map(
                    _simulate_task,
                    inputs
                )


            records = []

            for (
                (
                    component,
                    family,
                    total_dose,
                    parameters,
                    doses
                ),
                (
                    volumes,
                    states
                )
            ) in zip(
                meta,
                sim_results
            ):

                # --------------------------------------
                # SPECIÁLIS GÖRBE ELLENŐRZÉSE
                # --------------------------------------

                if not accept_function(
                    volumes,
                    doses
                ):
                    continue


                # Már megvan a szükséges darabszám.
                if len(records) >= remaining:
                    break


                sample_index = (
                    generated
                    + len(records)
                )

                floored = np.maximum(
                    volumes,
                    1e-3
                )

                log10_volume = np.log10(
                    floored
                )

                survival = int(
                    np.all(
                        volumes < 2000.0
                    )
                )


                records.append(
                    {
                        "patient_id":
                            f"G{sample_index + 1:08d}",

                        "component":
                            component,

                        "schedule_family":
                            family,

                        "parameters":
                            parameters,

                        "total_dose":
                            total_dose,

                        "doses":
                            doses,

                        "tumor_volume":
                            volumes,

                        "log10_tumor_volume":
                            log10_volume,

                        "survival":
                            survival,

                        "states":
                            states,
                    }
                )


            if h5 is not None:

                append_h5(
                    h5,
                    records,
                    args.save_states
                )

            else:

                for record in records:

                    write_jsonl_record(
                        jsonl_file,
                        record,
                        args.save_states
                    )


            generated += len(records)
            attempted += batch_n


            sensitive_count = sum(
                r["component"] == 0
                for r in records
            )

            resistant_count = (
                len(records)
                - sensitive_count
            )


            acceptance_rate = (
                generated / attempted
            )


            print(
                f"Generated {generated}/{args.samples} | "
                f"attempted={attempted} | "
                f"acceptance={acceptance_rate:.2%} | "
                f"last accepted: "
                f"sensitive={sensitive_count}, "
                f"resistant={resistant_count}"
            )


            if (
                attempted >= max_attempts
                and generated < args.samples
            ):

                raise RuntimeError(
                    f"Maximum attempts reached. "
                    f"Generated only "
                    f"{generated}/{args.samples} "
                    f"samples."
                )
        
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        if h5 is not None:
            h5.close()
        if jsonl_file is not None:
            jsonl_file.close()

    print(f"\nDone: {output.resolve()}")


def inspect_h5(path: Path):
    """Print a concise sanity-check summary of a generated HDF5 dataset."""
    with h5py.File(path, "r") as h5:
        n = h5["parameters"].shape[0]
        components = h5["component"][:]
        families = h5["schedule_family"][:]
        total_dose = h5["total_dose"][:]
        doses = h5["doses"][:]
        survival = h5["survival"][:]
        vols = h5["tumor_volume"][:]

        print(f"Samples: {n}")
        for i, name in enumerate(COMPONENT_NAMES):
            print(f"  {name:10s}: {(components == i).mean():.3%}")
        for i, name in enumerate(SCHEDULE_FAMILIES):
            print(f"  schedule {name:7s}: {(families == i).mean():.3%}")
        print(f"Total dose range: {total_dose.min():.4f} .. {total_dose.max():.4f} mg/kg")
        print(f"Maximum single dose: {doses.max():.6f} mg/kg")
        print(f"Survival share: {survival.mean():.3%}")
        print(f"Tumor-volume range: {vols.min():.6g} .. {vols.max():.6g} mm^3")


# ============================================================
# PARANCSSORI BEÁLLÍTÁSOK ÉS PROGRAMINDÍTÁS
# ============================================================
# Itt állítható a mintaszám, seed, processzorszám, generátortípus és a
# numerikus integrálás pontossága. A main() ezeket átadja a fenti általános
# generáló folyamatnak, majd igény esetén rövid ellenőrző összegzést ír ki.
def parse_args():
    parser = argparse.ArgumentParser(description="Generate training data for the tumor surrogate neural network.")
    parser.add_argument("--samples", type=int, default=1000, help="Number of virtual mice to generate.")
    parser.add_argument("--output", default="1K_zigzag_training_data_seed11111.h5", help="Output .h5 or .jsonl file.")
    parser.add_argument("--format", choices=["h5", "jsonl"], default="h5", help="Output format. HDF5 is recommended.")
    parser.add_argument("--distribution-csv", default="distribution_table.csv", help="Input distribution table from the project adat folder.")
    parser.add_argument("--seed", type=int, default=11111, help="Random seed for reproducibility.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel ODE simulation processes. Try CPU core count minus 1.")
    parser.add_argument("--batch-size", type=int, default=100, help="Samples generated/written per batch.")
    parser.add_argument("--rtol", type=float, default=1e-9, help="Relative tolerance of DOP853.")
    parser.add_argument("--atol", type=float, default=1e-11, help="Absolute tolerance of DOP853.")
    parser.add_argument("--save-states", action="store_true", help="Also save x1,x2,x3,x4 for each day (larger files).")
    parser.add_argument("--inspect", action="store_true", help="After generation, print a dataset sanity-check summary (HDF5 only).")
    parser.add_argument("--generator",choices=["general", "u","zigzag","extreme","segmented"],default="zigzag",help="Training-data generator type.")
    parser.add_argument("--max-attempts",type=int,default=0,help="Maximum candidate simulations. 0 = automatic.")
    args = parser.parse_args()

    if args.samples <= 0:
        parser.error("--samples must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    return args


def main():
    args = parse_args()
    generate_dataset(args)
    if args.inspect and args.format == "h5":
        print("\nSanity check:")

        output = DATA_DIR / Path(args.output).name

        inspect_h5(output)


if __name__ == "__main__":
    main()
