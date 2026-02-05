# Reinforcement Learning: Inventory Management

![Status](https://img.shields.io/badge/Status-Active-success)
![Python](https://img.shields.io/badge/Python-3.13+-blue)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

This project implements and compares **Dynamic Programming** and **Reinforcement Learning** approaches to solve a stochastic inventory management problem. Developed as part of the M2 MIASHS curriculum, the goal is to determine an optimal stationary policy $\pi^*$ that minimizes the total expected cost over an infinite horizon.

The project explores two distinct methods:
1.  **Model-Based (Dynamic Programming)**: Solving the Bellman optimality equation using Value Iteration with full knowledge of the system dynamics.
2.  **Model-Free (REINFORCE)**: Learning a parametric policy $\pi_\theta(u | x)$ from simulated trajectories without prior knowledge of the transition probabilities.

## Project Structure

The codebase is organized into paired Jupytext scripts and notebooks for better version control and readability.

- **`notebooks/1-dynamic-programming.ipynb`**: Implementation of Bellman iterations to derive the optimal policy $\pi^*$.
- **`notebooks/2-reinforce.ipynb`**: Implementation of the REINFORCE algorithm (Policy Gradient) to learn the policy from experience.
- **`PROJET.md`**: Detailed project specifications and mathematical formulation (in French).

## Getting Started

### Prerequisites

Ensure you have [uv](https://docs.astral.sh/uv/) installed on your system.

### Installation

Clone the repository and sync the environment:

```bash
git clone https://github.com/mathisdrn/reinforcement-learning.git
cd reinforcement-learning
uv sync
```

### Running the Notebooks

This project uses Jupytext. You can run the Python scripts directly or use an IDE to run the notebooks.

### Building the Documentation

The project is designed to be built as a static website using MyST.

```bash
# Build the HTML site locally
uv run myst build --html

# The site is deployed to GitHub Pages via CI/CD
```

## License

This project is licensed under the MIT License (Code) and CC-BY-SA-4.0 (Content).
