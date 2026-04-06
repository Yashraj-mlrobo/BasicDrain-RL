# BasicDrain-RL: Custom Environment & Training Loop 🧠⚙️

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Reinforcement Learning](https://img.shields.io/badge/RL-Stable_Baselines3-brightgreen)
![Gymnasium](https://img.shields.io/badge/Env-Gymnasium-orange)

## 📌 Project Overview
**BasicDrain-RL** is the backend machine learning repository for the Adaptive Maze Agent project. It contains the custom `gymnasium` environment, reward shaping logic, and training scripts used to teach a Proximal Policy Optimization (PPO) agent how to navigate claustrophobic, maze-like subterranean environments.

This repository generates the compiled `.zip` brain files that are later consumed by the 3D Digital Twin simulation.

---

## 🏗️ The Custom Environment

Standard RL environments are too simple for complex pipe navigation. We built a custom procedural grid environment from scratch.

* **Procedural Generation:** Every episode generates a random 20x20 grid featuring 14 dynamic "L-shape" walls and dead-end corridors to prevent the AI from simply memorizing a single route.
* **Observation Space (15 Inputs):** The agent does not see the whole map. It relies on localized telemetry:
  * Current Coordinates (X, Y)
  * Previous Coordinates (X, Y)
  * Target Coordinates (X, Y)
  * Battery Life Decay (Forcing efficiency)
  * **8-Way Diagonal LiDAR Array:** Raycasting sensors that return distance floats (-1.0 for walls, 0.0 for proximity, 1.0 for clear space).
* **Action Space:** Discrete 4-Way Movement (North, South, East, West).

---

## 📈 Training Architecture

The agent is trained using **Proximal Policy Optimization (PPO)** via the Stable Baselines3 library. 
* Trained for **1,000,000+ timesteps**.
* Utilizes a highly tuned reward function: high positive rewards for target acquisition, negative penalties for wall collisions, and minor step-penalties to encourage battery efficiency.

---

## 🚀 Installation & Training

**1. Clone and Install:**
```bash
git clone [https://github.com/yourusername/basicdrain-RL.git](https://github.com/yourusername/basicdrain-RL.git)
cd basicdrain-RL
pip install torch stable-baselines3 gymnasium numpy
```
**2. Train a New Model:**
```bash
python train.py
```
(This will output a best_model.zip file containing the optimized tensor weights).

Develope by Yash Raj Bhatnagar | Amity University Mumbai

