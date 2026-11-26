# NBA 2026-27 Season Simulator & Washington Wizards Floor-Spacing Model

A Python and Jupyter Notebook analytics project that:
1. Models the **2026–27 NBA regular season** across all 30 teams using opponent-adjusted Ridge ratings, Dean Oliver's Four Factors, and a **10,000-run Monte Carlo rest-of-season simulator**.
2. Reconstructs **exact 5-man lineups, possession stints, and half-court shot charts** from 2026–27 Washington Wizards play-by-play data to test **why the Wizards are struggling despite adding Trae Young, Anthony Davis, and No. 1 pick AJ Dybantsa**—specifically diagnosing floor spacing, shot quality (`xEFG%`) vs. shooting slump, and Washington's two-way roster trade-off.

## Project Structure
```text
nba-wizards-model/
├── nba_wizards_spacing_model.ipynb  # Interactive & pre-executed diagnostic notebook
├── src/
│   ├── data.py                      # ESPN NBA API loader + local JSON cache (30 teams + Wizards PBP)
│   ├── season_model.py              # Ridge team ratings, Four Factors regression, Monte Carlo season sim
│   ├── spacing.py                   # 5-man lineup reconstructor, xEFG% shot-quality model, synergy regression
│   └── plotting.py                  # NBA efficiency landscape, half-court shot charts, lineup & counterfactual plots
├── tests/
│   └── test_models.py               # Unit tests
└── data/                            # Cached ESPN JSONs and processed 2026-27 CSVs
```

## Quick Start
```bash
pytest
jupyter lab nba_wizards_spacing_model.ipynb
```
