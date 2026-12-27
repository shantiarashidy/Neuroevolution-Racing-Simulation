# Neuroevolution-Racing-Simulation
A 2D racing simulation where autonomous cars learn to navigate a track using neural networks and genetic algorithms, featuring real-time neural network visualization.
# Neuroevolution Racer

A 2D racing simulation that demonstrates neuroevolution using neural networks and genetic algorithms.

Autonomous cars learn to navigate a racing track through successive generations. Each car is controlled by a small feed-forward neural network, while a genetic algorithm evolves the network parameters based on driving performance.

The simulation also provides a real-time visualization of the neural network, including neuron activations, connection weights, sensor readings, and driving decisions.

## Features

- **Neural Network:** A feed-forward neural network with a 5-8-2 architecture.
- **Genetic Algorithm:** Evolution through selection, crossover, mutation, and elitism.
- **Autonomous Driving:** Cars use five distance sensors to detect track boundaries.
- **Fitness Evaluation:** Agents are evaluated based on track progress, survival time, and lap completion.
- **Live Visualization:** Real-time visualization of neural network connections and activations.
- **Best Model Saving:** Automatically saves the best-performing neural network.

## Technologies

- Python
- NumPy
- Pygame

## Neural Network Architecture

The network consists of three layers:

| Layer | Neurons | Description |
|---|---:|---|
| Input | 5 | Distance sensor readings |
| Hidden | 8 | Feature processing |
| Output | 2 | Steering and throttle |

The network receives five sensor readings representing different directions around the car and produces two outputs:

- **Steering:** Controls the direction of the car.
- **Throttle:** Controls acceleration.

## Genetic Algorithm

Each car represents an individual with its own neural network parameters (genome).

The evolutionary process uses:

1. **Fitness Evaluation:** Measures driving performance.
2. **Selection:** Tournament selection chooses parents.
3. **Crossover:** Combines parameters from two parent networks.
4. **Mutation:** Introduces random changes to network parameters.
5. **Elitism:** Preserves the best-performing individuals across generations.

This process repeats until the simulation is stopped.

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/neuroevolution-racer.git
cd neuroevolution-racer
```

Install the dependencies:

```bash
pip install numpy pygame
```

## Usage

Run the simulation:

```bash
python neuroevolution_racer.py
```

### Controls

| Key | Action |
|---|---|
| SPACE | Pause / Resume |
| F | Toggle simulation speed (1x / 5x) |
| N | Force the next generation |
| R | Restart with a new random population |
| ESC | Quit |

## Model Saving

The simulation automatically saves the best-performing neural network to:

```text
best_racer.npz
```

The file contains the best network's genome, fitness score, and generation number.

## Project Purpose

This project was developed as a practical demonstration of neuroevolution, combining neural networks and evolutionary algorithms to create autonomous agents capable of learning through repeated evaluation and optimization.

It is intended as an educational and experimental simulation rather than a realistic vehicle-driving model.
