# 🧗 Cliff Walking: SARSA vs. Q-Learning Reinforcement Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-00E5FF?logo=openai&logoColor=white)](https://gymnasium.farama.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-4DABCF?logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557c?logo=python&logoColor=white)](https://matplotlib.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end reinforcement learning project where **I implemented SARSA (On-Policy TD Control)** and **Q-Learning (Off-Policy TD Control)** from scratch in Python using OpenAI Gymnasium's `CliffWalking-v1` environment.

In this project, **I explored** the classic Sutton & Barto trade-off between **online learning safety** and **optimal greedy performance** under $\epsilon$-greedy exploration ($\epsilon=0.1$).

---

## 📌 Key Results

* **SARSA**: Learned a safer 17-step policy (Reward: -17) around the top edge to avoid falling off the cliff during exploration.
* **Q-Learning**: Learned the mathematically optimal 13-step policy (Reward: -13) along the cliff edge.
* **Training Rewards**: SARSA achieved better online training rewards with fewer cliff falls.
* **Exploration Impact**: Q-Learning experienced frequent cliff falls (-100 penalty) during training whenever $\epsilon$-greedy exploration triggered near the edge.

---

## 📌 Environment & Problem Formulation

The **Cliff Walking** environment is a 4×12 grid world where the agent starts at state 36 `[3, 0]` (bottom-left) and aims to reach the goal state 47 `[3, 11]` (bottom-right).

<p align="center">
  <img src="plots/Environment.png" alt="Cliff Walking Environment Layout" width="90%"/>
</p>

### Key Grid Rules & Reward Structure

- **State Space**: 48 discrete states (`0` to `47`) across a 4×12 matrix.
- **Action Space**: 4 discrete actions — `0: UP`, `1: RIGHT`, `2: DOWN`, `3: LEFT`.
- **Step Penalty**: `-1` reward for every standard movement to encourage finding the shortest path.
- **The Cliff**: States `37` through `46` along the bottom row. Stepping onto the cliff incurs a severe penalty of `-100` and immediately resets the agent back to the starting state `36`.

---

## 🧠 Algorithmic Trade-offs: SARSA vs. Q-Learning

<p align="center">
  <img src="plots/Learned_Paths_Policy_Map.png" alt="Learned Policy Trajectories" width="90%"/>
</p>

| Parameter / Feature    | SARSA (On-Policy)                                                      | Q-Learning (Off-Policy)                                                       |
| :--------------------- | :--------------------------------------------------------------------- | :---------------------------------------------------------------------------- |
| **Update Rule**        | $Q(S, A) \leftarrow Q(S, A) + \alpha [R + \gamma Q(S', A') - Q(S, A)]$ | $Q(S, A) \leftarrow Q(S, A) + \alpha [R + \gamma \max_a Q(S', a) - Q(S, A)]$  |
| **Policy Type**        | On-Policy (evaluates & improves current $\epsilon$-greedy policy)      | Off-Policy (evaluates greedy policy while following $\epsilon$-greedy)        |
| **Learned Route**      | **Safe Path** (takes long route around the top edge)                   | **Optimal Path** (walks directly along the cliff edge)                        |
| **Training Reward**    | **Higher** (fewer cliff falls during exploration)                      | **Lower** (frequent cliff falls due to $\epsilon=0.1$ random steps near edge) |
| **Greedy Eval Result** | **-17 Reward** (17 steps, zero risk of falling)                        | **-13 Reward** (13 steps, mathematical shortest path)                         |

---

## 📊 Training Convergence & Experimental Results

**I trained both algorithms over 500 episodes** using identical hyperparameters:

- **Discount Factor ($\gamma$)**: `0.99`
- **Learning Rate ($\alpha$)**: `0.5`
- **Exploration Rate ($\epsilon$)**: `0.1`

### Reward Convergence (25-Episode Moving Average)

<p align="center">
  <img src="plots/Reward_Convergence_Comparison.png" alt="Reward Convergence" width="85%"/>
</p>

### Step Count Convergence (25-Episode Moving Average)

<p align="center">
  <img src="plots/Episode_Length_Convergence.png" alt="Episode Length Convergence" width="85%"/>
</p>

### Maximum Q-Value State Heatmaps

<p align="center">
  <img src="plots/Q_Value_Heatmaps.png" alt="Q-Value Heatmaps" width="90%"/>
</p>

---

## 💡 Core Insights & Key Takeaways

1. **Why SARSA Learns the Safe Path**: In my experiments, I observed that because SARSA factors in the next _actual_ action taken by the $\epsilon$-greedy policy ($A'$), it learns that standing on row 2 carries a risk of taking a random `DOWN` step into the cliff (-100). Thus, it backs away and travels via row 0/1.
2. **Why Q-Learning Learns the Optimal Path**: Q-Learning assumes greedy target selection ($\max_a Q(S', a)$) regardless of exploratory noise. It learns that walking row 2 yields the shortest path (13 steps), accepting that random exploration will occasionally knock it into the cliff during training.
3. **My Real-World Engineering Takeaway**: In real-world robotics, autonomous driving, or medical ML where mistakes carry high operational cost or physical hazard, SARSA (or Safe RL) is preferred over pure off-policy optimal Q-Learning.

---

## 📁 Project Structure

```text
Cliff_Walking-Reinforcement_Learning_SARSA_Q_Learning/
├── Cliff_Walking_SARSA_QLearning.ipynb   # Main Jupyter Notebook (code, plots & live animation)
├── README.md                              # Comprehensive project documentation
├── requirements.txt                       # Environment dependencies
└── plots/                                 # High-resolution generated comparative plots
    ├── Environment.png
    ├── Learned_Paths_Policy_Map.png
    ├── Reward_Convergence_Comparison.png
    ├── Episode_Length_Convergence.png
    └── Q_Value_Heatmaps.png
```

---

## 🛠️ How to Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/sanjaynayak1224/Cliff_Walking-Reinforcement_Learning_SARSA_Q_Learning.git
cd Cliff_Walking-Reinforcement_Learning_SARSA_Q_Learning
```

### 2. Spin Up a Virtual Environment

```bash
python -m venv .venv
# PowerShell (Windows)
.venv\Scripts\Activate.ps1
# Mac/Linux
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Notebook & View Visual Plots & Live Animation

Open `Cliff_Walking_SARSA_QLearning.ipynb` in VS Code or JupyterLab, select `.venv` as your Python interpreter, and execute all cells.

> 💡 **Visual Outputs & Execution Design**:
>
> - ⚡ **Fast Headless Training**: Training over 500 episodes (Cell 10 & Cell 13) runs in fast headless simulation mode without any visual window delays.
> - 📊 **Comparative Plots (Cells 16–19)**: Automatically generates and displays all 4 comparative visual plots (Reward Convergence, Episode Length Convergence, Learned Policy Grid Map, and Q-Value Heatmaps).
> - 🧪 **Final Testing Evaluation Rendering**:
>   - **Individual Desktop GUI Windows (Cell 11 & Cell 14)**: Opens Pygame windows evaluating the final learned greedy policy step-by-step.
>   - **Live Dual Side-by-Side Animation (Cell 22)**: Animates both final learned policies (**SARSA** on left vs **Q-Learning** on right) concurrently side-by-side **right inside your notebook cell output** in VS Code!

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
