# Predictive Maintenance Console

A two-stage machine learning system that predicts equipment failure and, when a failure is likely, identifies the most probable failure type. Built on the [AI4I 2020 Predictive Maintenance Dataset](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification/data).

- **Stage 1**: Binary classification — will the machine fail? (Random Forest)
- **Stage 2**: If failure is predicted, which type? — Tool Wear (TWF), Heat Dissipation (HDF), Power Failure (PWF), Overstrain (OSF), Random Failure (RNF) (Random Forest)

The project has two parts:
- **`main.py`** — a FastAPI backend serving predictions from the trained models
- **`frontend-app/`** — a React + Vite dashboard for entering sensor readings and viewing diagnostics in real time

## Features

- Real-time sensor input via sliders and numeric fields (air/process temperature, rotational speed, torque, tool wear)
- Two-stage prediction: failure probability, then failure-type breakdown
- Session history of recent diagnostics
- Clean, responsive dashboard UI

