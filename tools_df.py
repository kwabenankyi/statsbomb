import pandas as pd
from pathlib import Path
import polars as pl

def expand_column_pd(df, col):
    expanded = df[col].dropna().apply(pd.Series).add_prefix(f'{col}_')
    df = df.drop(columns=[col])
    df = df.join(expanded)
    return df

NON_PLAYING_EVENTS_IDS = [5, 18, 19, 26, 27, 29, 34, 35, 36, 40]

def _transform_events_df(df: pl.DataFrame) -> pl.DataFrame:
    base_columns = [
        "id", "index", "period", "timestamp", "minute", "second", "type", "possession",
        "possession_team", "play_pattern", "team", "duration", "tactics", "match_id",
        "related_events", "player", "position", "location",
    ]
    df = df.select(base_columns + [c for c in df.columns if c not in base_columns])

    def set_to_id(value):
        return int(value["id"]) if isinstance(value, dict) and "id" in value else value

    id_cols = ["type", "possession_team", "play_pattern", "team", "player", "position"]
    df = df.with_columns(
        pl.col(column).map_elements(set_to_id, return_dtype=pl.Int64).alias(column)
        for column in id_cols
    )

    cols_to_expand = df.columns[18:]
    for col in cols_to_expand:
        dtype = df.schema[col]
        if isinstance(dtype, pl.Struct):
            df = df.with_columns(
                pl.col(col).struct.field(field.name).alias(f"{col}_{field.name}")
                for field in dtype.fields
            ).drop(col)

    for col in df.columns:
        dtype = df.schema[col]
        if isinstance(dtype, pl.Struct) and "id" in {field.name for field in dtype.fields}:
            df = df.with_columns(pl.col(col).struct.field("id").alias(col))

    df = df.filter(~pl.col("type").is_in(NON_PLAYING_EVENTS_IDS)).drop("tactics")

    end_loc_cols = [s for s in df.columns if "end_location" in s]
    outcome_cols = [s for s in df.columns if "outcome" in s]
    type_cols = [s for s in df.columns if "_type" in s]
    technique_cols = [s for s in df.columns if "technique" in s]
    body_part_cols = [s for s in df.columns if "body_part" in s]
    aerial_won_cols = [s for s in df.columns if "aerial_won" in s]

    df = df.with_columns(
        pl.coalesce(end_loc_cols).alias("end_location"),
        pl.coalesce(outcome_cols).alias("outcome"),
        pl.coalesce(type_cols).alias("action_type"),
        pl.coalesce(technique_cols).alias("technique"),
        pl.coalesce(body_part_cols).alias("body_part"),
        pl.coalesce(aerial_won_cols).alias("aerial_won"),
    ).drop(end_loc_cols + outcome_cols + type_cols + technique_cols + body_part_cols + aerial_won_cols)

    all_null_columns = [
        column for column in df.columns
        if df.get_column(column).null_count() == df.height
    ]
    df = df.drop(all_null_columns)

    # raw card ids are 5 (red), 6 (second yellow), 7 (yellow); 72 - x maps them to 67, 66, 65 (info/behaviour.json)
    df = df.with_columns(
        (pl.lit(72) - pl.col("foul_committed_card")).alias("foul_committed_card"),
        (pl.lit(72) - pl.col("bad_behaviour_card")).alias("bad_behaviour_card"),
    )

    df = df.with_columns(
        pl.col("location").list.get(0, null_on_oob=True).alias("location_x"),
        pl.col("location").list.get(1, null_on_oob=True).alias("location_y"),
        pl.col("end_location").list.get(0, null_on_oob=True).alias("end_location_x"),
        pl.col("end_location").list.get(1, null_on_oob=True).alias("end_location_y"),
    ).drop(["location", "end_location"])

    df = df.with_columns(
        pl.col("timestamp").str.extract(r"\.(\d+)", 1).fill_null("0").cast(pl.Int64).alias("millisecond")
    )

    return df

def json_events_to_df(json_files: list[str | Path]) -> pl.DataFrame:
    event_frames = []
    for file in json_files:
        file = Path(file)
        event_frames.append(
            pl.read_json(file, infer_schema_length=None).with_columns(
                pl.lit(int(file.stem), dtype=pl.Int64).alias("match_id")
            )
        )

    events_df = pl.concat(event_frames, how="diagonal_relaxed")
    return _transform_events_df(events_df)