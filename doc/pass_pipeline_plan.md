# Plan: Simplified pass prep, with one-hot and nulls handled in the run notebook

Prep only reshapes and scales the data: it drops the unused columns, merges `out` into a six-class `outcome`, and keeps categories as raw ids. The run notebook handles nulls and does all one-hot encoding from `info/*.json`.

## Phase A: Prep notebook (`df_360_ml_prep_for_passes.ipynb`)

1. Create `info/pass_outcome_merged.json` with six entries:
   - 0 Complete
   - 1 Incomplete_In_Play
   - 2 Out
   - 3 Offside
   - 4 Injury_Clearance
   - 5 Unknown
2. In the cell that builds `df_360_normalised`, right after `src` is filtered to passes, overwrite `outcome` with the merged class:
   - 75 or `out == True` → 2
   - 9 → 1
   - 76 → 3
   - 74 → 4
   - 77 → 5
   - anything else (completed passes, where outcome is null) → 0

   The merged column has no nulls. *Depends on 1 for the names only.*
3. In the same cell, add `out`, `technique`, `pass_no_touch`, `counterpress`, `aerial_won`, `type` and `pass_recipient` to `DROP_COLS`. *Depends on 2, which reads `out`.*
4. In the same cell, delete these `_lin(...)` calls so the columns stay raw ids:
   - `position`, `play_pattern`, `pass_height`, `outcome`, `action_type`, `technique`, `body_part`, `type`
   - `goalkeeper_position`, `foul_committed_card`, `bad_behaviour_card`

   Remove the `EVENT_TYPE_MAX` load as well.

   Keep the scaling for x/y coordinates, angles, `pass_length`, `period`, `millisecond`, `timestamp` and `duration`, the per-match scaling of `possession` and `index`, and the Int8 conversion of booleans. Do no null handling.
5. In the denorm-maps cell, remove `DISCRETE_COLS`, `NAME_SOURCES`, `load_names` and the discrete branch of `denormalise()`. Keep the continuous, per-match and boolean entries. *Depends on 4.*
6. In the save cell, remove the `'discrete'` block from `maps_json`. The parquet and maps JSON keep the same paths. *Depends on 5.*
7. Delete the checks cell at the end and the empty "save denorm maps" cell.

## Phase B: Run notebook (`df_360_ml_run_for_passes.ipynb`)

*Depends on Phase A outputs.*

8. Add a new cell after the drop-all-null step (`df_360_passes_norm_d = drop_columns_that_are_all_null(...)`) that one-hot encodes from JSON:
   - Set the mapping from column to JSON file:

     | Column | JSON file |
     |---|---|
     | `play_pattern` | `info/play_pattern.json` |
     | `position` | `info/position.json` |
     | `pass_height` | `info/pass_height.json` |
     | `action_type` | `info/pass_type.json` |
     | `body_part` | `info/pass_body_part.json` |
     | `outcome` | `info/pass_outcome_merged.json` |

   - For each id in the file, create an Int8 column named `{col}_{name}`, lower-case with underscores.
   - Add a `{col}_none` column for rows that are null.
   - Keep `outcome` as a 0–5 number in an `outcome_class` column, then drop the original columns.
   - Expose a helper that turns base column names into the generated one-hot names.
9. In the column-list cell, update the lists. *Depends on 8.*
   - `target_columns`: remove `out`, `pass_no_touch` and `pass_recipient`. Expand `pass_height` and `outcome` with the helper.
   - `input_columns`: remove `counterpress`, `technique` and `aerial_won`. Expand `play_pattern`, `position`, `action_type` and `body_part` with the helper.
   - `not_useful_columns`: set to empty.
10. In the `fill_null(0)` cell, the list keeps only `under_pressure`, `off_camera` and the target columns. Remove `counterpress`, `technique`, `aerial_won`, `action_type` and `body_part`. The existing `fill_null(-1)` for the missing 360 slots stays.

## Relevant files

- `info/pass_outcome_merged.json`: new.
- `df_360_ml_prep_for_passes.ipynb`: the normalisation, denorm-maps and save cells; delete the checks cell and the empty final cell.
- `df_360_ml_run_for_passes.ipynb`: the new one-hot cell, plus the column-list and `fill_null` cells.
- `tools_df.py` is not changed.

## Verification (manual, no extra cells)

1. After prep, the parquet has none of the seven removed columns, and `outcome` has values only in 0–5.
2. In the run notebook, each one-hot group adds up to 1 on every row.
3. Every name in `input_columns` and `target_columns` exists in the dataframe.

## Decisions

- Categories stay as raw ids in the parquet, with one-hot encoding and nulls handled only in the run notebook.
- `goalkeeper_position`, `foul_committed_card` and `bad_behaviour_card` are expected to be all null for passes, so the existing drop-all-null step removes them. They aren't one-hot encoded.
- Excluded: graph construction and the existing split and tensor bugs in the run notebook.
