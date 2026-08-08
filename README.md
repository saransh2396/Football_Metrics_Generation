# Football Analytics — Scoresway Pipeline

Modular PyCharm version of `Data_Preparation_Scoresway.ipynb`.

## Layout

```
football_analytics/
├── config.py                  # every hardcoded path/constant from the notebook, in one place
├── requirements.txt
├── main.py                    # orchestrates the full pipeline (run this)
├── src/
│   ├── coordinate_extraction.py   # parse pass/shot qualifier strings        (cell 4)
│   ├── data_loader.py              # load Excel files + first cleanup pass   (cells 5-7)
│   ├── event_sequences.py          # assisted shots, rapid plays, counters   (cell 17)
│   ├── xt_model.py                 # xT grid lookup + half-space passes      (cells 19, 22)
│   ├── team_match_metrics.py       # Field Tilt %, PPDA per match            (cell 23)
│   ├── passing_sequences.py        # sequence detection, high turnovers      (cells 24, 26)
│   ├── player_aggregation.py       # player event table -> team/player rollups (cells 29-44)
│   ├── carries.py                  # carry detection + aggregation           (cells 45-52)
│   ├── sca_gca.py                  # possession id, SCA/GCA detection        (cells 55-68)
│   └── exporter.py                 # write Teams/Players CSVs                (cell 72)
└── plots/
    ├── passing_network.py          # (cell 81)
    ├── xt_zone.py                  # (cell 82, duplicate cell 83 dropped)
    ├── pass_heatmap.py             # (cell 85)
    ├── shots_map.py                # (cells 86-87)
    ├── pressure_map.py             # (cell 88)
    ├── turnovers_map.py            # (cells 89-90)
    ├── defensive_actions_map.py    # (cells 91-95)
    ├── metrics_comparison.py       # (cell 96)
    └── pdf_utils.py                # PDF merge, consolidated from 4 near-identical cells (97-100)
```

## What changed vs. the notebook

- **All `os.chdir(...)` calls are gone.** Every path now lives in `config.py`
  — edit the paths at the top of that file once per machine/run instead of
  hunting through cells.
- **Every exploratory/commented-out/duplicate cell was dropped** (e.g. the
  `extra_full_data` experiment, the duplicate `xT_zone_graph` definition in
  cell 83, the four nearly-identical PDF-merge cells 97-100, and every
  `df.head()` / `df.unique()` inspection cell). The underlying analytical
  logic itself is preserved as-is — same thresholds, same column names, same
  formulas — just organised into functions that take dataframes in and
  return dataframes out instead of relying on notebook-global state.
- **The League Analysis section (cells 73-78) was empty in the notebook**
  (just blank cells under a markdown header), so there's nothing to port —
  it's a natural place to add new per-league plots if you build that out.

## Running it

1. Edit the paths and `TEAM`/`COMPETITION_LABEL` constants in `config.py`.
2. `pip install -r requirements.txt`
3. `python main.py` — this builds the team/player CSVs and (unless you
   comment out `run_team_visual_report(data)`) the full PDF visual report
   for `config.TEAM`.

You can also import any individual function from `src/` or `plots/` and use
it on its own — every function takes the dataframes/paths it needs as
arguments rather than reading from globals, so nothing requires running the
whole pipeline first except where the data genuinely depends on an earlier
step (e.g. plots need `final_df_pass` / `after_passing_sequence_df` from
`build_team_and_player_tables()`).
