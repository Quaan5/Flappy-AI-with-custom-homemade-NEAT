# Flappy Bird AI - Custom Neuroevolution

An experimental Flappy Bird game whose agent is trained with a small custom
neuroevolution implementation inspired by NEAT (NeuroEvolution of Augmenting
Topologies). The project does not use `neat-python` for its custom trainer and
does not claim to implement every part of the original NEAT algorithm.

## Features

- Play the game with the saved custom agent.
- Train a population of agents over multiple generations.
- Evolve connection weights and network structure using mutation and
  crossover.
- Group genomes into species using a compatibility distance.
- Run unit tests for the independent NEAT implementation.

## Project structure

```text
.
├── assets/                 # optional local location for the game images
├── bird.py                 # bird movement and rendering
├── constant_image.py       # game constants, display, and image loading
├── custom_neat.py          # genes, genomes, mutation, crossover, population
├── custom_train.py         # game-based fitness evaluation and training loop
├── fitness.py              # isolated survival, pipe, and collision score changes
├── flappy_custom_neat.py   # game runner using best_bird.pkl
├── pipe.py                 # pipe generation, movement, collisions, scoring
├── best_bird.pkl           # saved custom-genome checkpoint
├── tests/
│   └── test_custom_neat.py # unit tests for the custom NEAT code
├── requirements.txt        # runtime dependency
├── requirements-dev.txt    # runtime and development dependencies
└── pyproject.toml          # pytest and Ruff configuration
```

The game modules are kept as separate top-level files because this is a small
project with a single game and a single custom trainer. The AI algorithm,
training loop, and game components have distinct responsibilities without
adding extra package layers.

## Requirements and installation

Python 3.13 and Pygame 2.6.1 were used to verify this setup. Create and activate
a virtual environment from the project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

For running the game or trainer without development tools, install only the
runtime dependency:

```powershell
python -m pip install -r requirements.txt
```

The game image files are not included in this repository. Provide these files
in an `assets` folder inside the project, or in an `assets` folder beside the
project directory:

- `flappybirdbg.png`
- `green_pipe.png`
- `flappybird.png`

`constant_image.py` checks these two locations. The local assessment workspace
has the assets in the sibling `assets` folder. A fresh GitHub clone needs the
image files supplied separately before the game or training program can start.

## Run the game

From the project directory:

```powershell
python flappy_custom_neat.py
```

The window opens at a start screen; click to begin. The agent loaded from
`best_bird.pkl` controls the bird. The game ends after a collision and can be
restarted with a click. The runner loads the checkpoint relative to its own
file, so it does not depend on the shell's current directory.

## Start AI training

```powershell
python custom_train.py
```

The trainer simulates 100 genomes per generation, with four inputs and one
output. It runs for up to 50 generations and stops early if a genome reaches
the configured fitness threshold of 300. Per-generation best fitness and
species counts are printed. The best genome is saved to `best_bird.pkl` in the
project directory; training replaces that checkpoint when a new best genome
is found.

Training runs through the Pygame window and requires a display. It is not a
headless or instant command.

## Custom NEAT-inspired implementation

`custom_neat.py` contains:

- `NodeGene` and `ConnectionGene` records for network structure.
- `InnovationTracker` to reuse innovation identifiers for repeated
  connections.
- `Genome` initialisation, sigmoid activation, weight mutation, connection
  mutation, and node-splitting mutation.
- `crossover` to combine matching genes and retain genes from the fitter
  parent.
- `genome_distance`, `Species`, and `Population` for compatibility grouping
  and reproduction.

Each initial genome has four input nodes fully connected to one output node.
The game's four inputs, in order, are:

1. Horizontal distance from the bird to the next pipe.
2. Bird-top distance from the bottom of the upper pipe.
3. Distance from the bird bottom to the top of the lower pipe.
4. The bird's vertical velocity.

The network returns one sigmoid output. A value greater than `0.5` causes the
bird to jump; otherwise it continues falling. The activation uses the
NEAT-style sigmoid scaling factor `4.9`.

### Fitness and training process

For each genome, the trainer adds elapsed frame time while the bird is alive,
adds 5 when a pipe is passed, and subtracts 5 on collision. Genomes are
evaluated together in the game. The population then groups similar genomes,
keeps the best genome in each species, selects parents from the stronger
members, crosses them over, and mutates offspring. This is a project-specific
NEAT-inspired implementation, not a full reproduction of the published NEAT
algorithm.

## Tests and code quality

Run the unit tests and Ruff checks from the project directory:

```powershell
python -m pytest
ruff check .
ruff format --check .
```

The tests cover genome initialisation, innovation identifiers, network
activation and input validation, node mutation, fitter-parent crossover,
population reproduction, and sigmoid stability.

## Screenshots and results

No screenshots, benchmark results, or training logs are included in the
repository. Capture a screenshot of the running game or the terminal output
from an actual training run if you want to present those results; do not infer
performance from the saved checkpoint alone.

## Future improvements

- Include properly licensed game assets or document a reproducible asset
  acquisition process.
- Separate game simulation from rendering to support fast, headless fitness
  evaluation.
- Add configurable training parameters and repeatable random seeds.
- Record per-generation fitness history and compare runs.

## AI assistance and acknowledgments

The existing custom neuroevolution implementation was developed with
Claude AI by Anthropic, based on the original project requirements. This
project explores evolutionary AI rather than reproducing every feature of the
original NEAT method. The assessment improvements in this branch were made
with AI-assisted development support; the implementation and test results
should be reviewed by the project owner before submission.

- NEAT: inspiration for the evolutionary approach.
- Claude AI: assistance with the original algorithm design and code
  generation.
