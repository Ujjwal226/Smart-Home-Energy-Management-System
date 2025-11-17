# src/controller.py

import json
from pathlib import Path
import numpy as np
import pandas as pd
import random
from itertools import product

import skfuzzy as fuzz
from deap import base, creator, tools, algorithms


# -----------------------------
# Fuzzy helpers
# -----------------------------

def create_universe(min_val, max_val, num_points=100):
    margin = 2.0
    start = min_val - margin
    end = max_val + margin
    return np.linspace(start, end, num_points)


def create_triangular_mfs(universe, n_terms=3):
    """
    Create n_terms triangular membership functions evenly spread
    over the given universe.
    Returns: list of (a, b, c) tuples.
    """
    min_u = universe[0]
    max_u = universe[-1]
    if n_terms < 2:
        raise ValueError("Need at least 2 terms")

    centers = np.linspace(min_u, max_u, n_terms)
    params = []
    for i in range(n_terms):
        if i == 0:
            a = min_u
            b = centers[0]
            c = centers[1]
        elif i == n_terms - 1:
            a = centers[-2]
            b = centers[-1]
            c = max_u
        else:
            a = centers[i - 1]
            b = centers[i]
            c = centers[i + 1]
        params.append((a, b, c))
    return params


def build_fuzzy_memberships(train_df, input_cols, n_terms=3):
    """
    Build fuzzy universes, membership functions, and
    precomputed membership matrices for each input variable.

    Returns dict with:
      - input_cols
      - unis: list of universes
      - mfs_list: list of lists of membership functions
      - mem_list: list of membership matrices (n_terms x n_samples)
      - rule_combos: list of tuples of label indices
    """
    unis = []
    mfs_list = []
    mem_list = []

    for col in input_cols:
        vals = train_df[col].values
        uni = create_universe(vals.min(), vals.max())
        params = create_triangular_mfs(uni, n_terms)
        mfs = [fuzz.trimf(uni, p) for p in params]
        mem = np.vstack([
            fuzz.interp_membership(uni, mfs[i], vals)
            for i in range(n_terms)
        ])

        unis.append(uni)
        mfs_list.append(mfs)
        mem_list.append(mem)

    # Rule combinations: each rule is a tuple of label indices for each variable
    n_inputs = len(input_cols)
    rule_combos = list(product(range(n_terms), repeat=n_inputs))

    return {
        "input_cols": input_cols,
        "unis": unis,
        "mfs_list": mfs_list,
        "mem_list": mem_list,
        "rule_combos": rule_combos,
        "n_terms": n_terms,
    }


# -----------------------------
# GA evaluation
# -----------------------------

def evaluate_individual(individual, mem_list, rule_combos, y_true):
    """
    Evaluate GA individual (list of 0/1 rule decisions).
    Uses precomputed membership matrices in mem_list.

    mem_list: list of arrays, each (n_terms x n_samples)
    rule_combos: list of tuples (label_idx per variable)
    """
    n_samples = y_true.shape[0]
    correct = 0

    for i in range(n_samples):
        on_strength = 0.0
        off_strength = 0.0

        for gene_idx, rule in enumerate(rule_combos):
            strength = 1.0
            # Multiply membership degrees of each variable in the rule
            for var_idx, lbl_idx in enumerate(rule):
                strength *= mem_list[var_idx][lbl_idx, i]

            if strength <= 0.0:
                continue

            if individual[gene_idx] == 1:
                on_strength += strength
            else:
                off_strength += strength

        pred = 1 if on_strength >= off_strength else 0
        if pred == y_true[i]:
            correct += 1

    accuracy = correct / float(n_samples)
    return (accuracy,)


def run_ga_for_output(y_true, fuzzy_info,
                      n_generations=20, pop_size=30,
                      cx_prob=0.8, mut_prob=0.1):
    """
    Run GA to optimize rule vector (0/1) for one appliance.
    """
    mem_list = fuzzy_info["mem_list"]
    rule_combos = fuzzy_info["rule_combos"]
    n_rules = len(rule_combos)

    # Define DEAP types once
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual,
                     toolbox.attr_bool, n_rules)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def eval_ind(individual):
        return evaluate_individual(individual, mem_list, rule_combos, y_true)

    toolbox.register("evaluate", eval_ind)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=pop_size)

    # Optional stats
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("avg", np.mean)
    stats.register("max", np.max)

    pop, logbook = algorithms.eaSimple(
        pop, toolbox,
        cxpb=cx_prob,
        mutpb=mut_prob,
        ngen=n_generations,
        stats=stats,
        verbose=True,
    )

    best_ind = tools.selBest(pop, 1)[0]
    return list(best_ind)


# -----------------------------
# Smart Home Controller
# -----------------------------

class SmartHomeController:
    """
    Fuzzy + GA based smart home energy controller.

    - Uses temperature, humidity, uv_index always
    - Optionally uses precipitation & pressure
    - Learns rule sets for fan, light, ac
    - Can cache/load GA results to/from disk
    """

    TERM_NAMES = ["Low", "Medium", "High"]

    def __init__(
        self,
        df: pd.DataFrame,
        use_extra_sensors: bool = False,
        n_generations: int = 20,
        pop_size: int = 30,
        random_seed: int = 42,
        cache_path: Path | None = None,
        use_cache: bool = True,
    ):
        random.seed(random_seed)
        np.random.seed(random_seed)

        # Ensure cache directory exists if a path is given
        self.cache_path = cache_path
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)

        # Shuffle and train/test split
        df = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
        n = len(df)
        train_size = int(0.8 * n)
        self.train_df = df.iloc[:train_size].reset_index(drop=True)
        self.test_df = df.iloc[train_size:].reset_index(drop=True)

        self.use_extra_sensors = use_extra_sensors
        self.n_generations = n_generations
        self.pop_size = pop_size

        # Choose which input columns to use
        base_inputs = ["temperature", "humidity", "uv_index"]
        extra_inputs = ["precipitation", "pressure"]

        if use_extra_sensors:
            input_cols = base_inputs + extra_inputs
        else:
            input_cols = base_inputs

        self.input_cols = input_cols

        # Build fuzzy structures from training data only
        self.fuzzy_info = build_fuzzy_memberships(self.train_df, input_cols)
        self.n_rules = len(self.fuzzy_info["rule_combos"])

        # Try to load cached GA solution if available
        if use_cache and self.cache_path is not None and self.cache_path.exists():
            self._load_from_cache()
        else:
            # Train GA for each appliance
            self._train_ga_and_evaluate()
            # Save to cache if requested
            if use_cache and self.cache_path is not None:
                self._save_to_cache()

    # ---------- caching helpers ----------

    def _save_to_cache(self):
        data = {
            "use_extra_sensors": self.use_extra_sensors,
            "input_cols": self.input_cols,
            "n_generations": self.n_generations,
            "pop_size": self.pop_size,
            "n_rules": self.n_rules,
            "best_fan": self.best_fan,
            "best_light": self.best_light,
            "best_ac": self.best_ac,
            "fan_test_acc": self.fan_test_acc,
            "light_test_acc": self.light_test_acc,
            "ac_test_acc": self.ac_test_acc,
        }
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _load_from_cache(self):
        with open(self.cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Basic sanity: ensure configuration matches
        if data.get("use_extra_sensors") != self.use_extra_sensors:
            # Config mismatch; ignore cache and retrain
            self._train_ga_and_evaluate()
            self._save_to_cache()
            return

        self.best_fan = list(data["best_fan"])
        self.best_light = list(data["best_light"])
        self.best_ac = list(data["best_ac"])
        self.fan_test_acc = float(data["fan_test_acc"])
        self.light_test_acc = float(data["light_test_acc"])
        self.ac_test_acc = float(data["ac_test_acc"])
        self.n_rules = int(data.get("n_rules", len(self.fuzzy_info["rule_combos"])))

    # ---------- GA training & evaluation ----------

    def _train_ga_and_evaluate(self):
        y_fan_train = self.train_df["fan"].values.astype(int)
        y_light_train = self.train_df["light"].values.astype(int)
        y_ac_train = self.train_df["ac"].values.astype(int)

        # Train GA for each appliance
        self.best_fan = run_ga_for_output(
            y_fan_train, self.fuzzy_info,
            n_generations=self.n_generations,
            pop_size=self.pop_size
        )

        self.best_light = run_ga_for_output(
            y_light_train, self.fuzzy_info,
            n_generations=self.n_generations,
            pop_size=self.pop_size
        )

        self.best_ac = run_ga_for_output(
            y_ac_train, self.fuzzy_info,
            n_generations=self.n_generations,
            pop_size=self.pop_size
        )

        # Evaluate on test set
        self.fan_test_acc = self.evaluate_accuracy(self.test_df, "fan", self.best_fan)
        self.light_test_acc = self.evaluate_accuracy(self.test_df, "light", self.best_light)
        self.ac_test_acc = self.evaluate_accuracy(self.test_df, "ac", self.best_ac)

    # ------------- internal helpers -------------

    def _build_input_vector(self, temp, hum, uv, precip, pressure):
        if self.use_extra_sensors:
            return [temp, hum, uv, precip, pressure]
        return [temp, hum, uv]

    def _fuzzy_infer_single(self, input_values, rule_vector):
        """
        Apply fuzzy inference with given rule_vector (0/1) for a single
        (possibly multi-dimensional) input sample.
        input_values: list/array of inputs in order of self.input_cols
        """
        fi = self.fuzzy_info
        unis = fi["unis"]
        mfs_list = fi["mfs_list"]
        rule_combos = fi["rule_combos"]

        # Compute membership degrees for each variable
        deg_list = []
        for var_idx, val in enumerate(input_values):
            uni = unis[var_idx]
            mfs = mfs_list[var_idx]
            degrees = np.array([
                fuzz.interp_membership(uni, mfs[i], val)
                for i in range(len(mfs))
            ])
            deg_list.append(degrees)

        on_strength = 0.0
        off_strength = 0.0

        for gene_idx, rule in enumerate(rule_combos):
            strength = 1.0
            for var_idx, lbl_idx in enumerate(rule):
                strength *= deg_list[var_idx][lbl_idx]

            if strength <= 1e-6:
                continue

            if rule_vector[gene_idx] == 1:
                on_strength += strength
            else:
                off_strength += strength

        return 1 if on_strength >= off_strength else 0

    def _infer_with_details(self, input_values, rule_vector):
        """
        Same as _fuzzy_infer_single but also returns:
          - on_strength, off_strength
          - list of top rules (index, strength, labels)
        """
        fi = self.fuzzy_info
        unis = fi["unis"]
        mfs_list = fi["mfs_list"]
        rule_combos = fi["rule_combos"]

        deg_list = []
        for var_idx, val in enumerate(input_values):
            uni = unis[var_idx]
            mfs = mfs_list[var_idx]
            degrees = np.array([
                fuzz.interp_membership(uni, mfs[i], val)
                for i in range(len(mfs))
            ])
            deg_list.append(degrees)

        on_strength = 0.0
        off_strength = 0.0
        per_rule = []

        for gene_idx, rule in enumerate(rule_combos):
            strength = 1.0
            for var_idx, lbl_idx in enumerate(rule):
                strength *= deg_list[var_idx][lbl_idx]

            if strength <= 1e-6:
                continue

            per_rule.append((gene_idx, rule, rule_vector[gene_idx], strength))

            if rule_vector[gene_idx] == 1:
                on_strength += strength
            else:
                off_strength += strength

        pred = 1 if on_strength >= off_strength else 0

        # Sort by strength descending, keep top 5
        per_rule.sort(key=lambda x: x[3], reverse=True)
        top_rules = per_rule[:5]

        # Convert to readable dictionary list
        readable_rules = []
        for idx, rule, action, strength in top_rules:
            conds = {}
            for var_idx, lbl_idx in enumerate(rule):
                var_name = self.input_cols[var_idx]
                label_name = self.TERM_NAMES[lbl_idx]
                conds[var_name] = label_name
            readable_rules.append({
                "rule_index": idx,
                "conditions": conds,
                "action": "ON" if action == 1 else "OFF",
                "strength": float(strength),
            })

        return {
            "prediction": int(pred),
            "on_strength": float(on_strength),
            "off_strength": float(off_strength),
            "top_rules": readable_rules,
        }

    def suggest_ac_temperature(self, temp, hum):
        """
        Simple heuristic for AC setpoint based on temperature & humidity.
        """
        if temp >= 35:
            base = 22
        elif temp >= 30:
            base = 23
        elif temp >= 25:
            base = 24
        else:
            base = 26

        if hum > 80:
            base -= 1
        elif hum < 40:
            base += 1

        return int(np.clip(base, 20, 28))

    # ------------- public API -------------

    def predict(self, temp, hum, uv, precip=None, pressure=None):
        """
        Predict fan, light, ac, and ac_temp (if AC is ON).

        If self.use_extra_sensors is True, precip and pressure
        must be provided and will be used.
        """
        if self.use_extra_sensors:
            if precip is None or pressure is None:
                raise ValueError(
                    "precipitation and pressure must be provided when "
                    "use_extra_sensors=True"
                )
        else:
            precip = 0.0
            pressure = 0.0

        input_values = self._build_input_vector(temp, hum, uv, precip, pressure)

        fan_state = self._fuzzy_infer_single(input_values, self.best_fan)
        light_state = self._fuzzy_infer_single(input_values, self.best_light)
        ac_state = self._fuzzy_infer_single(input_values, self.best_ac)

        # Hard safety rule: if very hot, force AC ON
        if temp >= 35:
            ac_state = 1

        ac_temp = None
        if ac_state == 1:
            ac_temp = self.suggest_ac_temperature(temp, hum)

        return {
            "fan": fan_state,
            "light": light_state,
            "ac": ac_state,
            "ac_temp": ac_temp,
        }

    def explain_device(self, device, temp, hum, uv, precip=None, pressure=None):
        """
        Returns detailed explanation for a single device:
          - prediction
          - on_strength, off_strength
          - top_rules (conditions, action, strength)
        """
        if self.use_extra_sensors:
            if precip is None or pressure is None:
                raise ValueError(
                    "precipitation and pressure must be provided when "
                    "use_extra_sensors=True"
                )
        else:
            precip = 0.0
            pressure = 0.0

        input_values = self._build_input_vector(temp, hum, uv, precip, pressure)

        if device == "fan":
            rv = self.best_fan
        elif device == "light":
            rv = self.best_light
        elif device == "ac":
            rv = self.best_ac
        else:
            raise ValueError("device must be 'fan', 'light', or 'ac'")

        return self._infer_with_details(input_values, rv)

    def evaluate_accuracy(self, df, target_col, rule_vector):
        """
        Compute accuracy for a target (fan/light/ac) on a given DataFrame.
        """
        correct = 0

        for _, row in df.iterrows():
            temp = row["temperature"]
            hum = row["humidity"]
            uv = row["uv_index"]

            if self.use_extra_sensors:
                precip = row["precipitation"]
                pressure = row["pressure"]
            else:
                precip = 0.0
                pressure = 0.0

            input_values = self._build_input_vector(temp, hum, uv, precip, pressure)
            pred = self._fuzzy_infer_single(input_values, rule_vector)
            if pred == int(row[target_col]):
                correct += 1

        return correct / len(df)
