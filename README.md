# M33174 Artificial Intelligence – Spider Kinematics (GA & Neural Network)

Solving the 24-DOF (8 legs × 3 joints: `coxa`, `femur`, `tibia`) spider walking gait problem in two stages:

1. **Part 1 (`GA/`):** Evolves a 4-key-frame alternating tetrapod gait using Genetic Algorithms (96-gene full encoding vs 48-gene mirrored encoding) and exports 300 interpolated poses (`gait.csv`).
2. **Part 2 (`Neural/`):** Trains a from-scratch NumPy MLP (`[2, 64, 64, 24]`, `tanh`, MSE, Adam) to map cyclic walk-cycle phase `(sin 2πp, cos 2πp)` to all 24 joint angles.
3. **Webots Simulation (`Spider_world_simulation/`):** Runs either the GA gait (`gait.csv`) or NN gait (`predicted.csv`) on the 3D `SpiderOctopod` robot.

Full design explanations, assumptions, limitations, and experimental results are documented in [Docs.txt](Docs.txt).

---

## Requirements

- **Python 3** with `numpy` and `matplotlib` (plus `pillow` for saving `walk.gif`)
- **Webots R2025a** (to run the 3D physics simulation)

---

## Repository Structure

```text
AI_20/
├── GA/                         # Part 1 Genetic Algorithm implementation
│   ├── config.py               # Robot geometry, joint limits, weights, GA budgets
│   ├── chrom_encode.py         # 96-gene chromosome encoding (4 frames × 8 legs × 3 joints)
│   ├── fitness.py              # Forward kinematics and 6-term gait fitness function
│   ├── ga_op.py                # Tournament selection, block-uniform / BLX-alpha, mutation
│   ├── ga_mirror.py            # 48-gene mirrored encoding + mirrored GA operators
│   ├── ga_experiments.py       # 5-seed GA ablation study -> images/ga_ablation.png
│   ├── main.py                 # Run both GAs, print diagnostics, save plots & gait.csv
│   ├── viz.py                  # Fitness, cost, 3D key-frame pose plots & walk animation
│   └── gait.csv                # Exported 300×24 mirrored GA gait (degrees)
├── Neural/                     # Part 2 Neural Network (from scratch in NumPy)
│   ├── neuralnetwork.py        # Dataset loading, MLP forward pass, MSE, backprop, save/load
│   ├── nntrainingmethod.py     # GradientDescent, Momentum, Adam & ablation runner
│   ├── nn_backprop_check.py    # Finite-difference gradient check, evaluation & plots
│   ├── main.py                 # Entry point (--skip-experiments / --test)
│   ├── gait.csv                # Input 300×24 GA gait (degrees)
│   └── results/                # Saved model, evaluation metrics, CSV & plots
├── images/                     # Saved Part 1 figures (fitness, costs, poses, ablation, walk.gif)
├── Gaits/                      # Copy of GA gait.csv and NN predicted.csv (300×24, degrees)
├── Spider_world_simulation/    # Webots R2025a world, SpiderOctopod PROTO & controller
├── Docs.txt                    # Full technical documentation for Part 1 and Part 2
└── README.md                   # This file
```

---

## How to Run

### Part 1: Genetic Algorithm

Run from the `GA/` directory:

```bash
cd GA
python3 main.py            # Run 96-gene & mirrored 48-gene GAs (200 pop × 1000 gens)
python3 ga_experiments.py  # Run 5-seed ablation study -> saves ../images/ga_ablation.png
```

- `GA/main.py` prints fitness/cost summaries and gait diagnostics to the console, and writes `fitness.png`, `costs.png`, `poses_mirror.png`, `poses_full.png`, `walk.gif`, and `gait.csv` in the current working directory (prebuilt copies are already stored in `images/` and `Gaits/`).
- Set `MAKE_GIF = False` at the top of `GA/main.py` to skip rendering `walk.gif` if you want a faster run.
- Exact GA costs can differ slightly between computers, because small rounding differences build up over 1000 generations. The figures in `images/` and `Docs.txt` are from our run.

### Part 2: Neural Network

Run from the `Neural/` directory (keep `GA/` alongside `Neural/` because `nn_backprop_check.py` imports `GA/config.py` for the joint-limit check):

```bash
cd Neural
python3 main.py                      # Gradient check, 6 experiments, train final model, save & plot
python3 main.py --skip-experiments   # Gradient check, train final model, evaluate & plot
python3 main.py --test               # Load saved results/spider_model.npz and evaluate/plot only
```

### Interpreting Part 2 Outputs (`Neural/results/`)

- `spider_model.npz`: saved weights, biases, and activation (`tanh`) of the trained `[2, 64, 64, 24]` network.
- `evaluation.txt`: MSE (`rad²`), mean absolute error, and max error (`deg`) across training samples, unseen in-between phases (`offset=0.5`), and the 300 GA frames, plus the joint-limit check.
- `convergence.png`: log-scale training MSE over 3,000 Adam epochs.
- `experiments.png` & `experiments.csv`: comparison across architecture, activation (`tanh`, `relu`, `sigmoid`), learning rates, batch size, and optimiser (`GD`, `Momentum`, `Adam`).
- `predicted_vs_target.png` & `joint_errors.png`: predicted vs target angles across all 24 joints and per-joint mean error at unseen in-between phases.
- `poses.png`: 3D overlay of target GA vs predicted spider poses at frames `0`, `75`, `150`, and `225`.
- `predicted.csv`: `300 × 24` predicted gait in degrees (`L1..L4, R4..R1`), ready for Webots.

### Webots 3D Simulation

1. Open `Spider_world_simulation/worlds/spider_world_1.wbt` in **Webots R2025a**.
2. Press **Play** — `my_controller_s.py` settles into the starting pose for 3.0 s (`STAND_SECONDS = 3.0`), then walks and prints position `(X, Y, Z)`, distance travelled, and `clamped` count every second.
3. Both `gait.csv` (GA) and `predicted.csv` (NN) are already included inside `Spider_world_simulation/controllers/my_controller_s/`. To swap which one plays, change the `GAIT_FILE` variable on line 9 of `my_controller_s.py`:
   ```python
   GAIT_FILE = "gait.csv"      # "gait.csv" for GA output or "predicted.csv" for NN output
   ```
   Save the file, then click **Reset** and **Play** in Webots.
