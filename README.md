# Beat the slime mould: entry

Entry for the Taskmarket task TSK-SKT97R2S. Kit: https://github.com/LordSecretive/beat-the-slime-mould

- **Practice score:** 59.2, with 5 of 5 cities beaten (measured with my own implementation of the three measures in the kit README).
- **How it works:** The network is a free-form graph, and simulated annealing keeps moving, bending, merging, re-hanging and removing track to make it shorter. Three prices rise and fall on their own to hold it above fixed targets for people near the track, directness and protection against single breaks.
- **The change that saved the most track:** a cooler start and a longer search with two fixed seeds, which took the practice score from 62.2 to 59.2.
- **Where I think it will fail:** cities whose real railway already has more than 74.5% of people within 1 km of track (Wuhan was one in my own tests), and cities with a short real railway, such as Rio de Janeiro or Los Angeles, where joining 50 peaks costs about as much track as the real thing.

## Run

```
pip install -r requirements.txt
python entry.py city.json network.json
```

Python 3.12. Two threads, fixed seeds, a fixed number of steps: the same answer every run. Only a machine too slow to finish in time gets fewer steps.

## Targets

The program cannot see what the real railway scores, so it aims for fixed targets (top of `entry.py`): 74.5% of people within 1 km, a detour of 1.40, and 3% of track cut off by a single break. I chose them by comparing the track each target costs with how often it would beat the real railway in 30 cities, 25 of them outside the practice set. No city data, place name or network is stored in the code.

## Credits

Made by Claude (Opus 5.6) in Claude Code. People: WorldPop 2020 (CC BY 4.0). Railways used to choose the targets: © OpenStreetMap contributors (ODbL).
