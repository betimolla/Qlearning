# Q-Learning AI Agent

A Q-Learning AI that trains itself to play two games: FrozenLake and Taxi.

---

## What is Q-Learning?

Q-Learning is a type of AI training where the agent learns by trial and error.
It plays the game thousands of times, remembers what moves gave good or bad rewards,
and over time learns the best path to win.

The agent stores everything it learns in a **Q-table** (a grid of numbers).
Each row is a position in the game, each column is a possible move.
The higher the number, the better that move is from that position.

---

## Games

### 1. FrozenLake
```
S F F F
F H F H
F F F H
H F F G
```
- S = Start
- F = Safe frozen ice
- H = Hole (agent dies)
- G = Goal (green square 🎁)

The agent must navigate from the top left to the green square at the bottom right without falling into any holes.

**Settings:**
- Episodes: 10,000
- is_slippery: False (agent moves exactly where it decides)
- Alpha: 0.8
- Gamma: 0.99

### 2. Taxi
The agent drives a taxi around a city grid. It must:
1. Navigate to the passenger location
2. Pick up the passenger
3. Drive to the correct destination
4. Drop off the passenger

**Settings:**
- Episodes: 5,000
- Alpha: 0.7
- Gamma: 0.95

---

## How to Install

```bash
pip install gymnasium
pip install gymnasium[toy-text]
pip install matplotlib
pip install numpy
```

---

## How to Run

```bash
cd C:\Users\j\Downloads\QLEARNING
python qlearn.py
```

When prompted:
- Type `1` for FrozenLake
- Type `2` for Taxi

---

## How it Works

| Term | Meaning |
|------|---------|
| Episode | One full game from start to finish |
| Alpha | Learning rate - how fast the agent updates what it knows |
| Gamma | How much the agent values future rewards vs immediate ones |
| Epsilon | Exploration rate - how often the agent tries random moves |
| Q-table | The agent's brain - stores the best action for every position |

**Epsilon** starts at 1.0 (fully random) and decays to 0.01 (mostly smart) over training.
This means the agent explores randomly at first, then uses what it learned later.

**Q-Learning Formula:**
```
Q[state, action] = Q[state, action] + alpha * (reward + gamma * max(Q[next_state]) - Q[state, action])
```

---

## Project Structure

```
QLEARNING/
│
└── qlearn.py       # Main script with training and preview
└── README.md       # This file
```
