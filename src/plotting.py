"""Publication-grade Matplotlib visualizations for NBA 2026-27 season modeling & Wizards spacing diagnostics."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "navy": "#002B5C",       # Wizards Navy
    "red": "#E31837",        # Wizards Red
    "silver": "#C4CED4",
    "teal": "#2A9D8F",
    "amber": "#E9A03B",
    "slate": "#5D6D7E",
    "light": "#EAECEF",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.color": "#EEF0F2",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E0E0E0",
            "legend.fontsize": 8.5,
        }
    )


def plot_nba_efficiency_landscape(ratings_df: pd.DataFrame, highlight: str = "WSH") -> plt.Figure:
    """Scatter plot of Opponent-Adjusted Offensive vs. Defensive Rating for all 30 NBA teams."""
    apply_style()
    fig, ax = plt.subplots(figsize=(10.5, 6.8))

    other = ratings_df[ratings_df["abbr"] != highlight]
    target = ratings_df[ratings_df["abbr"] == highlight]

    ax.axhline(0.0, color="#888888", linestyle="--", linewidth=0.9)
    ax.axvline(0.0, color="#888888", linestyle="--", linewidth=0.9)

    ax.scatter(
        other["adj_off"], other["adj_def"],
        s=70, color=PALETTE["slate"], alpha=0.72, edgecolor="white", linewidth=0.8, zorder=3
    )
    for _, r in other.iterrows():
        ax.annotate(
            r["abbr"], (r["adj_off"], r["adj_def"]),
            textcoords="offset points", xytext=(4, 4), fontsize=8.2, color="#333333"
        )

    if not target.empty:
        tr = target.iloc[0]
        ax.scatter(
            [tr["adj_off"]], [tr["adj_def"]],
            s=170, color=PALETTE["red"], edgecolor=PALETTE["navy"], linewidth=1.8, zorder=5,
            label=f"Washington Wizards ({int(tr['wins'])}-{int(tr['losses'])}, Net {tr['adj_net']:+.1f})"
        )
        ax.annotate(
            "WSH", (tr["adj_off"], tr["adj_def"]),
            textcoords="offset points", xytext=(7, 6), fontsize=10, fontweight="bold", color=PALETTE["red"]
        )

    ax.text(0.98, 0.97, "Contenders\n(Good Off + Good Def)", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.5, color=PALETTE["teal"], fontweight="bold")
    ax.text(0.02, 0.03, "Rebuilding / Struggling\n(Weak Off + Weak Def)", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=8.5, color=PALETTE["red"], fontweight="bold")

    ax.set_xlabel("Opponent-Adjusted Offense (Pts/Game Above League Avg)")
    ax.set_ylabel("Opponent-Adjusted Defense (Pts/Game Prevented Above League Avg)")
    ax.set_title("2026-27 NBA Efficiency Landscape (Ridge Opponent-Adjusted Ratings)", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_projected_wins_east(sim_df: pd.DataFrame, highlight: str = "WSH") -> plt.Figure:
    """Horizontal bar + 10th-90th percentile range chart of projected 82-game wins in the Eastern Conference."""
    apply_style()
    east = sim_df[sim_df["conference"] == "East"].sort_values("proj_wins", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, 6.0))

    y = np.arange(len(east))
    colors = [PALETTE["red"] if ab == highlight else PALETTE["navy"] for ab in east["abbr"]]

    ax.barh(y, east["proj_wins"], color=colors, alpha=0.85, height=0.64)
    ax.errorbar(
        east["proj_wins"], y,
        xerr=[east["proj_wins"] - east["wins_p10"], east["wins_p90"] - east["proj_wins"]],
        fmt="none", ecolor="#222222", elinewidth=1.4, capsize=3, zorder=5
    )

    for i, r in east.iterrows():
        ax.text(
            r["wins_p90"] + 0.8, i,
            f"{r['proj_wins']:.1f} W  (Playoffs {r['playoff_pct']:.0f}% | Play-In {r['playin_pct']:.0f}%)",
            va="center", fontsize=8.3,
            fontweight="bold" if r["abbr"] == highlight else "normal",
            color=PALETTE["red"] if r["abbr"] == highlight else "#222222",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['abbr']} ({int(r['wins'])}-{int(r['losses'])})" for _, r in east.iterrows()])
    ax.set_xlim(0, max(east["wins_p90"].max() + 26, 78))
    ax.set_xlabel("Projected 2026-27 Wins (82-Game Season, Mean & 10th-90th Percentile)")
    ax.set_title("Eastern Conference Projected Win Totals (10,000-Run Monte Carlo Simulation)", loc="left")
    fig.tight_layout()
    return fig


def plot_wizards_four_factors(merged_ff: pd.DataFrame) -> plt.Figure:
    """Compare Wizards' offensive shooting & Four Factors percentiles against all 30 NBA teams."""
    apply_style()
    metrics = [
        ("ortg_raw", "Offensive Rating", False),
        ("efg_pct", "Effective FG%", False),
        ("three_pct", "3-Point %", False),
        ("three_rate", "3PA Rate (% of FGA)", False),
        ("tov_pct", "Turnover % (Lower=Better)", True),
        ("orb", "Off. Rebounds / Game", False),
        ("ftr_pct", "Free Throw Rate", False),
    ]
    wsh = merged_ff[merged_ff["abbr"] == "WSH"].iloc[0]
    pctiles = []
    labels = []
    annots = []
    for col, lbl, lower_better in metrics:
        s = merged_ff[col]
        if lower_better:
            p = (s >= wsh[col]).mean() * 100.0
        else:
            p = (s <= wsh[col]).mean() * 100.0
        pctiles.append(p)
        labels.append(lbl)
        annots.append(f"{wsh[col]:.1f} (Lg Avg {s.mean():.1f}, #{int(wsh[f'{col}_rank'])}/30)")

    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    y = np.arange(len(labels))[::-1]
    colors = [PALETTE["red"] if p < 35 else (PALETTE["amber"] if p < 60 else PALETTE["teal"]) for p in pctiles]
    ax.barh(y, pctiles, color=colors, height=0.62, alpha=0.9)
    ax.axvline(50.0, color="#666666", linestyle="--", linewidth=1.0)
    for yi, p, txt in zip(y, pctiles, annots):
        ax.text(min(p + 1.8, 102), yi, txt, va="center", fontsize=8.8)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 142)
    ax.set_xlabel("NBA League Percentile (Higher = Better)")
    ax.set_title("Washington Wizards Offensive Profile vs. 30-Team NBA Distribution (2026-27)", loc="left")
    fig.tight_layout()
    return fig


def _draw_nba_half_court(ax: plt.Axes) -> None:
    """Draw clean NBA half-court markings matching ESPN coordinates (x in [0, 50], hoop at (25, 0))."""
    lc = "#666666"
    lw = 1.1
    # Court outline (baseline y=-4 to halfcourt y=43)
    ax.plot([0, 50], [-4, -4], color=lc, lw=lw)
    ax.plot([0, 0], [-4, 43], color=lc, lw=lw)
    ax.plot([50, 50], [-4, 43], color=lc, lw=lw)
    ax.plot([0, 50], [43, 43], color=lc, lw=lw)
    # Paint (16 ft wide: x=17..33, baseline y=-4 to FT line y=15)
    ax.add_patch(patches.Rectangle((17, -4), 16, 19, fill=False, edgecolor=lc, lw=lw))
    # Free-throw circle
    ax.add_patch(patches.Circle((25, 15), 6, fill=False, edgecolor=lc, lw=lw))
    # Restricted area arc (4 ft radius)
    ax.add_patch(patches.Arc((25, 0), 8, 8, theta1=0, theta2=180, edgecolor=lc, lw=lw))
    # Hoop & backboard
    ax.add_patch(patches.Circle((25, 0), 0.75, fill=False, edgecolor=PALETTE["red"], lw=1.4))
    ax.plot([22, 28], [-0.75, -0.75], color=lc, lw=1.6)
    # 3-point corner lines (x=3 and x=47, y=-4 to y=10) & 3-point arc (23.75 ft radius)
    ax.plot([3, 3], [-4, 9.8], color=lc, lw=lw)
    ax.plot([47, 47], [-4, 9.8], color=lc, lw=lw)
    theta = np.degrees(np.arcsin(9.8 / 23.75))
    ax.add_patch(patches.Arc((25, 0), 47.5, 47.5, theta1=theta, theta2=180 - theta, edgecolor=lc, lw=lw))
    ax.set_xlim(-1, 51)
    ax.set_ylim(-5, 36)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def plot_wizards_shot_charts(shots_df: pd.DataFrame) -> plt.Figure:
    """Compare half-court shot charts in Double-Big (AD+Sarr) vs. Solo-Big (AD at Center) lineups."""
    apply_style()
    w = shots_df[shots_df["is_wizards"] == 1]
    buckets = [
        ("AD + Sarr (Double Big)", "Double-Big: AD + Sarr Together"),
        ("AD at Center (Solo Big)", "Spaced Frontcourt: AD at Center (Sarr Off)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4))

    for ax, (b_key, title) in zip(axes, buckets):
        sub = w[w["frontcourt_bucket"] == b_key]
        _draw_nba_half_court(ax)
        misses = sub[sub["made"] == 0]
        makes = sub[sub["made"] == 1]
        ax.scatter(misses["x"], misses["y"], color=PALETTE["red"], marker="x", s=26, alpha=0.55, label=f"Miss ({len(misses)})")
        ax.scatter(makes["x"], makes["y"], color=PALETTE["teal"], marker="o", s=28, alpha=0.72, edgecolor="white", lw=0.4, label=f"Make ({len(makes)})")

        efg = sub["efg_val"].mean() * 100.0 if len(sub) else np.nan
        xefg = sub["xefg_val"].mean() * 100.0 if len(sub) else np.nan
        rim_pct = (sub["zone"] == "Restricted Area").mean() * 100.0 if len(sub) else np.nan
        c3_pct = (sub["zone"] == "Corner 3").mean() * 100.0 if len(sub) else np.nan
        ax.set_title(
            f"{title}\nFGA={len(sub)} | eFG={efg:.1f}% (xEFG={xefg:.1f}%) | Rim={rim_pct:.1f}% | Corner3={c3_pct:.1f}%",
            fontsize=10.2,
        )
        ax.legend(loc="upper right", fontsize=8.2)

    fig.suptitle("Washington Wizards Half-Court Shot Chart: Frontcourt Spacing Comparison (2026-27)", fontsize=12.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_frontcourt_and_spacing_splits(
    fc_summary: pd.DataFrame,
    spacing_summary: pd.DataFrame,
) -> plt.Figure:
    """Two-panel bar chart showing ORtg, DRtg, and Net Rating by Frontcourt Pairing and Spacing Tier."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    for ax, df, col, title in [
        (axes[0], fc_summary, "frontcourt_bucket", "Efficiency by Frontcourt Configuration"),
        (axes[1], spacing_summary, "spacing_tier", "Efficiency by Exogenous Lineup Spacing Tier"),
    ]:
        x = np.arange(len(df))
        w = 0.34
        b1 = ax.bar(x - w / 2, df["ortg"], width=w, color=PALETTE["navy"], label="Off. Rating (Higher=Better)")
        b2 = ax.bar(x + w / 2, df["drtg"], width=w, color=PALETTE["red"], alpha=0.82, label="Def. Rating (Lower=Better)")

        for i, r in df.iterrows():
            net = r["net_rtg"]
            top = max(r["ortg"], r["drtg"]) + 2.0
            ax.text(
                i, top,
                f"Net {net:+.1f}\n({int(r['off_poss'])} poss)",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                color=PALETTE["teal"] if net >= 0 else PALETTE["red"],
            )

        ax.set_xticks(x)
        ax.set_xticklabels([s.replace(" (", "\n(") for s in df[col]], fontsize=8.5)
        ax.set_ylim(85, max(df[["ortg", "drtg"]].max().max() + 14, 132))
        ax.set_ylabel("Points per 100 Possessions")
        ax.set_title(title, loc="left")
        ax.legend(loc="lower right")

    fig.suptitle("2026-27 Washington Wizards Lineup Diagnostics: Frontcourt Fit & Floor Spacing", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_player_shot_quality_vs_actual(player_sq: pd.DataFrame) -> plt.Figure:
    """Compare Expected eFG% (shot quality) vs. Actual eFG% for Wizards rotation players."""
    apply_style()
    df = player_sq.sort_values("efg_minus_xefg", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    y = np.arange(len(df))

    for i, r in df.iterrows():
        color = PALETTE["teal"] if r["efg_minus_xefg"] >= 0 else PALETTE["red"]
        ax.plot([r["xefg_pct"], r["efg_pct"]], [i, i], color=color, linewidth=2.6, zorder=2)

    ax.scatter(df["xefg_pct"], y, color=PALETTE["navy"], s=75, zorder=4, label="Expected eFG% (Shot Quality)")
    ax.scatter(df["efg_pct"], y, color=PALETTE["red"], s=75, marker="D", zorder=5, label="Actual eFG% (Realized)")

    for i, r in df.iterrows():
        x_pos = max(r["xefg_pct"], r["efg_pct"]) + 1.0
        ax.text(
            x_pos, i,
            f"{r['efg_minus_xefg']:+.1f}% ({int(r['fga'])} FGA, {r['pts_above_expected']:+.1f} pts vs exp)",
            va="center", fontsize=8.4,
            color=PALETTE["teal"] if r["efg_minus_xefg"] >= 0 else PALETTE["red"],
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["shooter"])
    ax.set_xlim(32, max(df[["xefg_pct", "efg_pct"]].max().max() + 20, 78))
    ax.set_xlabel("Effective Field Goal Percentage (%)")
    ax.set_title("Shot Quality (xEFG%) vs. Actual Shot-Making (eFG%): Separating Scheme from Slump", loc="left")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_counterfactual_wizards_wins(cf_df: pd.DataFrame) -> plt.Figure:
    """Bar chart comparing Wizards' projected 2026-27 wins & Play-In odds under tactical/roster fixes."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    labels = [s.replace(" (", "\n(") for s in cf_df["Scenario"]]
    x = np.arange(len(labels))
    colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["navy"], PALETTE["teal"]]

    # Left: Projected Wins with 10th-90th band
    ax = axes[0]
    ax.bar(x, cf_df["Proj Wins"], color=colors[: len(x)], width=0.55, alpha=0.9)
    ax.errorbar(
        x, cf_df["Proj Wins"],
        yerr=[cf_df["Proj Wins"] - cf_df["P10 Wins"], cf_df["P90 Wins"] - cf_df["Proj Wins"]],
        fmt="none", ecolor="#222222", elinewidth=1.4, capsize=4, zorder=5
    )
    for i, r in cf_df.iterrows():
        ax.text(i, r["P90 Wins"] + 1.1, f"{r['Proj Wins']:.1f} W", ha="center", va="bottom", fontweight="bold", fontsize=9.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(0, max(cf_df["P90 Wins"].max() + 9, 55))
    ax.set_ylabel("Projected 2026-27 Wins (out of 82)")
    ax.set_title("Projected Wizards Win Total by Fix Scenario", loc="left")

    # Right: Postseason (Top 10) vs Bottom-4 Lottery Odds
    ax2 = axes[1]
    w = 0.34
    ax2.bar(x - w / 2, cf_df["Postseason (Top 10) %"], width=w, color=PALETTE["teal"], label="Playoff / Play-In Odds (Top 10 East)")
    ax2.bar(x + w / 2, cf_df["Bottom-4 Lottery %"], width=w, color=PALETTE["red"], alpha=0.82, label="Bottom-4 Lottery Odds")
    for i, r in cf_df.iterrows():
        ax2.text(i - w / 2, r["Postseason (Top 10) %"] + 1.5, f"{r['Postseason (Top 10) %']:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
        ax2.text(i + w / 2, r["Bottom-4 Lottery %"] + 1.5, f"{r['Bottom-4 Lottery %']:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.4)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Probability (%)")
    ax2.set_title("Postseason vs. Bottom-4 Lottery Probabilities", loc="left")
    ax2.legend(loc="upper right")

    fig.suptitle("Counterfactual 2026-27 Wizards Season Projections (10,000 Monte Carlo Runs)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig
