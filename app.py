# app.py

import streamlit as st
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from src.control import SmartHomeController


DATA_PATH = Path("data/smart_home_dataset_india.csv")


@st.cache_resource(show_spinner=True)
def load_controller(use_extra_sensors: bool):
    """
    Load dataset and SmartHomeController.
    Uses disk caching for GA rules:
    - If cache file exists => load rules, no GA training.
    - Else => train GA once, then save rules.
    """
    df = pd.read_csv(DATA_PATH)

    required_cols = [
        "temperature", "humidity", "uv_index",
        "precipitation", "pressure",
        "fan", "light", "ac"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    # Separate cache file for each configuration
    if use_extra_sensors:
        cache_path = Path("data/model_cache_extra_true.json")
    else:
        cache_path = Path("data/model_cache_extra_false.json")

    controller = SmartHomeController(
        df,
        use_extra_sensors=use_extra_sensors,
        n_generations=20,
        pop_size=30,
        cache_path=cache_path,
        use_cache=True,
    )
    return controller, df


def plot_membership(universe, mfs, labels, title):
    plt.figure()
    for mf, lbl in zip(mfs, labels):
        plt.plot(universe, mf, label=lbl)
    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Membership")
    plt.legend()
    plt.grid(True)
    st.pyplot(plt.gcf())
    plt.close()


def main():
    st.set_page_config(
        page_title="Smart Home Energy Management (Fuzzy + GA)",
        layout="wide"
    )

    st.title("🏠 Smart Home Energy Management using Fuzzy Logic & Genetic Algorithm")

    st.markdown(
        """
        This app uses a **Fuzzy Logic + Genetic Algorithm (GA)** controller  
        to decide whether to turn **Fan, Light, AC** ON/OFF based on:
        - Temperature  
        - Humidity  
        - UV Index  
        - (Optionally) Precipitation & Pressure  
        """
    )

    with st.sidebar:
        st.header("⚙️ Configuration")

        use_extra = st.checkbox(
            "Use extra sensors (precipitation & pressure)",
            value=False,
            help="If enabled, the controller uses precipitation & pressure in the fuzzy rules."
        )

        st.info(
            "On first run for each configuration, the GA is trained and "
            "the learned rules are saved to disk.\n\n"
            "Next runs load the saved rules instantly (no retraining)."
        )

    if not DATA_PATH.exists():
        st.error(f"Dataset not found at: `{DATA_PATH}`. Please place the CSV there.")
        return

    # Train/load controller (with caching)
    with st.spinner("Loading Fuzzy-GA controller (training only on first run)..."):
        try:
            controller, df = load_controller(use_extra)
        except Exception as e:
            st.error(f"Error while loading controller: {e}")
            return

    tab_control, tab_insights, tab_mf = st.tabs(
        ["🎛 Control Panel", "📈 Model Insights", "📉 Fuzzy Memberships"]
    )

    # =======================
    # TAB 1: CONTROL PANEL
    # =======================
    with tab_control:
        with st.expander("📊 Dataset Overview", expanded=False):
            st.write(f"**Total rows:** {len(df)}")
            st.write("**Columns:**", list(df.columns))
            st.dataframe(df.head())

        col_input, col_output = st.columns(2)

        # --------- Inputs ----------
        with col_input:
            st.subheader("🌡️ Input Conditions")

            # Use dataset ranges for sliders
            temp_min = float(df["temperature"].min())
            temp_max = float(df["temperature"].max())
            hum_min = float(df["humidity"].min())
            hum_max = float(df["humidity"].max())
            uv_min = float(df["uv_index"].min())
            uv_max = float(df["uv_index"].max())

            temperature = st.slider(
                "Temperature (°C)",
                min_value=round(temp_min) - 2,
                max_value=round(temp_max) + 2,
                value=min(30, round((temp_min + temp_max) / 2)),
            )

            humidity = st.slider(
                "Humidity (%)",
                min_value=max(0, int(hum_min)),
                max_value=min(100, int(hum_max)),
                value=min(60, int((hum_min + hum_max) / 2)),
            )

            uv_index = st.slider(
                "UV Index",
                min_value=max(0, int(uv_min)),
                max_value=int(uv_max) if uv_max > 0 else 11,
                value=min(5, int((uv_min + uv_max) / 2)),
            )

            precip = None
            pressure = None

            if use_extra:
                precip_min = float(df["precipitation"].min())
                precip_max = float(df["precipitation"].max())
                press_min = float(df["pressure"].min())
                press_max = float(df["pressure"].max())

                precip = st.slider(
                    "Precipitation",
                    min_value=float(round(precip_min, 1)),
                    max_value=float(round(precip_max, 1)),
                    value=float(round((precip_min + precip_max) / 2, 1)),
                    step=0.1,
                )

                pressure = st.slider(
                    "Pressure (hPa)",
                    min_value=int(press_min),
                    max_value=int(press_max),
                    value=int((press_min + press_max) / 2),
                )

            predict_btn = st.button("🔮 Predict Appliance States")

        # --------- Outputs ----------
        with col_output:
            st.subheader("⚡ Controller Output")

            if predict_btn:
                # Main prediction
                try:
                    if use_extra:
                        result = controller.predict(
                            temp=temperature,
                            hum=humidity,
                            uv=uv_index,
                            precip=precip,
                            pressure=pressure,
                        )
                    else:
                        result = controller.predict(
                            temp=temperature,
                            hum=humidity,
                            uv=uv_index,
                        )
                except Exception as e:
                    st.error(f"Prediction error: {e}")
                    result = None

                if result is not None:
                    fan_state = "ON" if result["fan"] == 1 else "OFF"
                    light_state = "ON" if result["light"] == 1 else "OFF"
                    ac_state = "ON" if result["ac"] == 1 else "OFF"

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Fan", fan_state)
                    c2.metric("Light", light_state)
                    c3.metric("AC", ac_state)

                    if result["ac"] == 1 and result["ac_temp"] is not None:
                        st.markdown("### ❄️ Recommended AC Setpoint")
                        st.metric("AC Temperature (°C)", f"{result['ac_temp']} °C")
                    else:
                        st.info("AC is OFF, so no temperature recommendation.")

                    # Explanations
                    st.markdown("### 🧠 Why did the controller decide this?")

                    expl_fan = controller.explain_device(
                        "fan", temperature, humidity, uv_index, precip, pressure
                    )
                    expl_light = controller.explain_device(
                        "light", temperature, humidity, uv_index, precip, pressure
                    )
                    expl_ac = controller.explain_device(
                        "ac", temperature, humidity, uv_index, precip, pressure
                    )

                    exp_col1, exp_col2, exp_col3 = st.columns(3)

                    for label, expl, col in zip(
                        ["Fan", "Light", "AC"],
                        [expl_fan, expl_light, expl_ac],
                        [exp_col1, exp_col2, exp_col3],
                    ):
                        with col:
                            col.subheader(label)
                            col.write(
                                f"ON strength: **{expl['on_strength']:.3f}**, "
                                f"OFF strength: **{expl['off_strength']:.3f}**"
                            )
                            with col.expander("Top contributing fuzzy rules"):
                                for r in expl["top_rules"]:
                                    cond_str = " AND ".join(
                                        f"{k} is {v}" for k, v in r["conditions"].items()
                                    )
                                    col.markdown(
                                        f"- IF {cond_str} → **{r['action']}** "
                                        f"(strength = {r['strength']:.3f})"
                                    )
            else:
                st.info("Set input values and click **Predict Appliance States** to see results.")

        # Model performance
        st.markdown("---")
        with st.expander("📈 Model Performance (Test Set)", expanded=True):
            st.write(
                "The controller was trained on 80% of the dataset and evaluated "
                "on the remaining 20%."
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Fan Accuracy", f"{controller.fan_test_acc * 100:.2f} %")
            c2.metric("Light Accuracy", f"{controller.light_test_acc * 100:.2f} %")
            c3.metric("AC Accuracy", f"{controller.ac_test_acc * 100:.2f} %")

            st.caption(
                "These accuracies reflect how well the GA-optimized fuzzy rules "
                "match the ground-truth appliance states in the dataset."
            )

    # =======================
    # TAB 2: MODEL INSIGHTS
    # =======================
    with tab_insights:
        st.subheader("📈 GA & Model Summary")

        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Configuration**")
            st.write(f"- Extra sensors enabled: `{use_extra}`")
            st.write(f"- Inputs: {', '.join(controller.input_cols)}")
            st.write(f"- Fuzzy terms per variable: 3 (Low/Medium/High)")
            st.write(f"- Number of fuzzy rules: **{controller.n_rules}**")

        with col_b:
            st.write("**GA Hyperparameters**")
            st.write(f"- Generations: **{controller.n_generations}**")
            st.write(f"- Population size: **{controller.pop_size}**")
            st.write("- Selection: Tournament (k=3)")
            st.write("- Crossover: Two-point")
            st.write("- Mutation: Bit flip (p=0.05)")

        st.markdown("### 🔍 Quick Test on Random Samples")

        sample_size = st.slider(
            "Number of random test samples",
            min_value=3, max_value=min(20, len(controller.test_df)), value=5
        )

        if st.button("Run sample check"):
            sample = controller.test_df.sample(sample_size, random_state=42).reset_index(drop=True)
            rows = []
            for _, row in sample.iterrows():
                if use_extra:
                    pred = controller.predict(
                        row["temperature"], row["humidity"], row["uv_index"],
                        row["precipitation"], row["pressure"]
                    )
                else:
                    pred = controller.predict(
                        row["temperature"], row["humidity"], row["uv_index"]
                    )
                rows.append({
                    "temperature": row["temperature"],
                    "humidity": row["humidity"],
                    "uv_index": row["uv_index"],
                    "fan_true": row["fan"],
                    "fan_pred": pred["fan"],
                    "light_true": row["light"],
                    "light_pred": pred["light"],
                    "ac_true": row["ac"],
                    "ac_pred": pred["ac"],
                })

            st.dataframe(pd.DataFrame(rows))

    # =======================
    # TAB 3: FUZZY MEMBERSHIPS
    # =======================
    with tab_mf:
        st.subheader("📉 Fuzzy Membership Functions")

        fi = controller.fuzzy_info
        labels = ["Low", "Medium", "High"]

        for idx, var_name in enumerate(controller.input_cols):
            uni = fi["unis"][idx]
            mfs = fi["mfs_list"][idx]
            st.markdown(f"#### {var_name}")
            plot_membership(uni, mfs, labels, f"{var_name} membership functions")


if __name__ == "__main__":
    main()
