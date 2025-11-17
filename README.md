# Smart Home Energy Management using Fuzzy Logic & Genetic Algorithm

This project implements a **Smart Home Energy Management System** that controls  
**Fan, Light, and AC** using a hybrid **Fuzzy Logic + Genetic Algorithm (GA)** approach.

## Features

- Uses environmental inputs:
  - Temperature
  - Humidity
  - UV Index
  - (Optionally) Precipitation & Pressure
- Learns fuzzy rule bases for:
  - Fan ON/OFF
  - Light ON/OFF
  - AC ON/OFF
- Suggests an **AC temperature setpoint** when AC is ON
- Provides a **Streamlit UI** to interactively test scenarios
- Evaluates train/test accuracy for each appliance

## Project Structure

```text
smart-home-energy-fuzzy-ga/
├─ README.md
├─ requirements.txt
├─ app.py                      # Streamlit UI
├─ data/
│  └─ smart_home_dataset_india.csv
└─ src/
   ├─ __init__.py
   └─ controller.py            # SmartHomeController (Fuzzy + GA)
