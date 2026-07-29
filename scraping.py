import time
import warnings

import database
import pandas
import pybaseball
from pybaseball import cache

warnings.filterwarnings("ignore", category=FutureWarning, module="pybaseball.statcast")


def scrape_batters(
    end_season: int = 2025,
    batch_size: int = 100,
    db: database.BaseballDatabase | None = None,
):
    if db is None:
        db = database.BaseballDatabase()
    start_season = db.get_most_recent_batter_date()

    fails = []

    for season in range(start_season, end_season + 1):
        print(f"Starting on season: {season}")
        batters = pybaseball.batting_stats_bref(season)[["mlbID", "BA", "SLG"]]
        batters["season"] = season

        print(f"Found {len(batters)} in {season}, loading")

        cols = ["mlbID", "season", "BA", "SLG"]
        result = list(batters[cols].itertuples(index=False, name=None))

        chunks = [result[i : i + batch_size] for i in range(0, len(result), batch_size)]

        for chunk in chunks:
            fails.append(db.load_many_batters(chunk))

        time.sleep(3)  # we'll be nice to BRef

    print("Failed with:")
    for failure in fails:
        print(failure)

    return fails


def scrape_pitchers(
    end_season: int = 2025,
    batch_size: int = 100,
    db: database.BaseballDatabase | None = None,
):
    def small_frequencies_to_families(row: pandas.Series) -> pandas.Series:
        PITCH_TYPE_TO_FAMILY = {
            "n_ff": "fastball",
            "n_si": "fastball",
            "n_fc": "fastball",
            "n_sl": "breaking",
            "n_st": "breaking",
            "n_sv": "breaking",
            "n_cu": "breaking",
            "n_ch": "offspeed",
            "n_fs": "offspeed",
            "n_kn": "knuckleball",
            # Legacy / Rare
            "n_ep": "offspeed",
            "n_fo": "offspeed",
            "n_sc": "breaking",
        }
        counts = {"fastball": 0.0, "offspeed": 0.0, "breaking": 0.0, "knuckleball": 0.0}

        frequency_cols = row.drop(["pitcher", "season"]).fillna(0.0)

        for frequency, value in frequency_cols.items():
            assert isinstance(frequency, str)  # Make the checker happy
            counts[PITCH_TYPE_TO_FAMILY[frequency]] += value

        identifiers = row[["pitcher", "season"]]
        return pandas.concat([identifiers, pandas.Series(counts)])

    if db is None:
        db = database.BaseballDatabase()
    start_season = db.get_most_recent_pitcher_date()

    fails = []

    for season in range(start_season, end_season + 1):
        raw = pybaseball.statcast_pitcher_pitch_arsenal(season, 1, "n_").drop(
            columns=["last_name, first_name"]
        )
        raw["season"] = season

        summary_frequency_df = pandas.DataFrame(
            columns=[
                "pitcher",
                "season",
                "fastball",
                "offspeed",
                "breaking",
                "knuckleball",
            ]
        )

        for _, row in raw.iterrows():
            summary_frequency_df = pandas.concat(
                [summary_frequency_df, small_frequencies_to_families(row).to_frame().T],
                ignore_index=True,
            )

        result = list(
            summary_frequency_df[
                ["pitcher", "season", "fastball", "offspeed", "breaking", "knuckleball"]
            ].itertuples(index=False, name=None)
        )

        chunks = [result[i : i + batch_size] for i in range(0, len(result), batch_size)]

        for chunk in chunks:
            fails.append(db.load_many_pitchers(chunk))

        print(season, "fails:", fails)

        time.sleep(3)  # we'll be nice to the server


def scrape_pitch_details(
    start_season: int = 2015,
    end_season: int = 2025,
    batch_size: int = 10000,
    db: database.BaseballDatabase | None = None,
):

    if db is None:
        db = database.BaseballDatabase()

    fails = []

    cache.enable()
    cols = [
        "season",
        "game_date",
        "game_type",
        "game_id",  # game_pk
        "at_bat_id",  # at_bat_number
        "pitch_id",  # pitch_number
        "inning",
        "ball_count",  # balls
        "strike_count",  # strikes
        "out_count",  # outs_when_up
        "is_runner_on_first",
        "is_runner_on_second",  # solve this group with notna
        "is_runner_on_third",
        "score_differential",  # solve with batting - fielding
        "pitcher_hand",  # p_throws
        "batter_hand",  # stand
        "pitcher_id",  # pitcher
        "batter_id",  # batter
        "outcome",  # type
        "pitch_type",
    ]

    for season in range(start_season, end_season + 1):
        print(f"Starting on season: {season}")
        pitches = pybaseball.statcast(f"{season}-01-01", f"{season}-12-31")
        pitches["season"] = season

        # turn ids into t/f in correct column, drop old column
        pitches["is_runner_on_first"] = pitches["on_1b"].notna()
        pitches.drop(columns="on_1b", inplace=True)
        pitches["is_runner_on_second"] = pitches["on_2b"].notna()
        pitches.drop(columns="on_2b", inplace=True)
        pitches["is_runner_on_third"] = pitches["on_3b"].notna()
        pitches.drop(columns="on_3b", inplace=True)

        # convert keys that exist but are incorrect
        renames = {
            "game_pk": "game_id",
            "at_bat_number": "at_bat_id",
            "pitch_number": "pitch_id",
            "balls": "ball_count",
            "strikes": "strike_count",
            "outs_when_up": "out_count",
            "p_throws": "pitcher_hand",
            "stand": "batter_hand",
            "pitcher": "pitcher_id",
            "batter": "batter_id",
            "type": "outcome",
        }
        pitches.rename(columns=renames, inplace=True)

        # add score differential
        pitches["score_differential"] = pitches["bat_score"] - pitches["fld_score"]

        # change from pandas timestamp to string
        pitches["game_date"] = pitches["game_date"].dt.strftime("%Y-%m-%d")

        # trim to desired columns
        pitches = pitches[cols]

        # handle batching and insert
        result = list(pitches[cols].itertuples(index=False, name=None))

        # sqlite won't flatten to natural types so they get stuck on pandas natives
        result = [
            tuple(x.item() if hasattr(x, "item") else x for x in row)
            for row in pitches[cols].itertuples(index=False, name=None)
        ]

        chunks = [result[i : i + batch_size] for i in range(0, len(result), batch_size)]

        for idx, chunk in enumerate(chunks):
            print(f"Inserting chunk {idx} of {len(chunks) - 1} from season {season}")
            fails.extend(db.load_many_pitch_details(chunk))

    return fails


if __name__ == "__main__":
    # print("Scraping Batter Data")
    # scrape_batters()
    # print("Scraping Pitcher Data")
    # scrape_pitchers()
    # print("Scraping Pitch Data")
    # scrape_pitch_details(2016, 2025)
    database.BaseballDatabase().populate_pitch_family()
