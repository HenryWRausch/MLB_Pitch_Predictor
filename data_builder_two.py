# DB is so hugely ballooned I'm going to be handling a lot of stuff ourself here

# create feature files with count specific pitch frequency

import argparse
import logging
import sys

import data
import database
import numpy


def main():
    def check_batter_cache(batter_id: int, season: int):
        if (batter_id, season) not in batter_cache:
            batter_cache[batter_id, season] = db.get_batter_by_season_id(
                season, batter_id
            )
        # -1 is reserved as league-average sentinel
        return (
            batter_cache[batter_id, season]
            if batter_cache[batter_id, season]
            else batter_cache[-1, season]
        )

    parser = argparse.ArgumentParser(
        description="Generate the model for classifying fastball or not fastball"
    )
    parser.add_argument(
        "-x",
        "--x-location",
        dest="x_location",
        help="Path to feature data",
        default="x.npy",
    )
    parser.add_argument(
        "-y",
        "--y-location",
        dest="y_location",
        help="Path to target data",
        default="y.npy",
    )
    parser.add_argument(
        "-p",
        "--pitch-count",
        default=25,
        help="Minimum pitch count for player to get entry",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Display info logs",
    )
    args = parser.parse_args()

    level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger(__name__)

    db = database.BaseballDatabase()

    y_map = {"offspeed": 0, "breaking": 1, "knuckleball": 2}

    batter_cache: dict[tuple[int, int], tuple[float, float]] = {}  # id, season : stats
    for season in db.get_batter_averages():
        batter_cache[-1, season[0]] = season[1:]

    pitcher_cache = {}  # (season, count) : [fastball, breaking, offspeed, knuckle]

    # build the season aggregates
    logger.info("Building season pitcher defaults")
    cursor = db.conn.cursor()
    q = """
        SELECT 0.0 AS fastball_frequency,
            SUM(CASE pitch_family WHEN 'breaking' THEN 1 ELSE 0 END) * 1.0 / COUNT(pitch_family) AS breaking_frequency,
            SUM(CASE pitch_family WHEN 'offspeed' THEN 1 ELSE 0 END) * 1.0 / COUNT(pitch_family) AS offspeed_frequency,
            SUM(CASE pitch_family WHEN 'knuckleball' THEN 1 ELSE 0 END) * 1.0 / COUNT(pitch_family) AS knuckleball_frequency,
            season as season,
            ball_count as balls,
            strike_count as strikes
        FROM pitch_details
        WHERE pitch_family IN ('breaking', 'offspeed', 'knuckleball')
        GROUP BY season, ball_count, strike_count
        """

    cursor.execute(q)
    for row in cursor.fetchall():
        pitcher_cache[(row["season"], (row["balls"], row["strikes"]))] = [
            row["fastball_frequency"],
            row["breaking_frequency"],
            row["offspeed_frequency"],
            row["knuckleball_frequency"],
        ]

    # key by players
    logger.info("Generating player frequencies at point in time")
    # windowed to avoid time leak considering pitches we haven't thrown yet
    q = """WITH windowed AS (
                SELECT
                    id,
                    pitcher_id AS mlb_id,
                    season,
                    ball_count AS balls,
                    strike_count AS strikes,
                    SUM(CASE pitch_family WHEN 'fastball' THEN 1 ELSE 0 END) OVER w * 1.0
                        / NULLIF(COUNT(pitch_family) OVER w, 0) AS fastball_frequency,
                    SUM(CASE pitch_family WHEN 'breaking' THEN 1 ELSE 0 END) OVER w * 1.0
                        / NULLIF(COUNT(pitch_family) OVER w, 0) AS breaking_frequency,
                    SUM(CASE pitch_family WHEN 'offspeed' THEN 1 ELSE 0 END) OVER w * 1.0
                        / NULLIF(COUNT(pitch_family) OVER w, 0) AS offspeed_frequency,
                    SUM(CASE pitch_family WHEN 'knuckleball' THEN 1 ELSE 0 END) OVER w * 1.0
                        / NULLIF(COUNT(pitch_family) OVER w, 0) AS knuckleball_frequency,
                    COUNT(pitch_family) OVER w AS prior_pitch_count
                FROM pitch_details
                WHERE pitch_family IN ('breaking', 'offspeed', 'knuckleball')
                WINDOW w AS (
                    PARTITION BY pitcher_id, season, ball_count, strike_count
                    ORDER BY game_date, at_bat_id, pitch_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                )
            )
            SELECT * FROM windowed WHERE prior_pitch_count >= ?
            ORDER BY id DESC;"""  # desc so we can pop instead of searching or shifting

    cursor.execute(q, (args.pitch_count,))
    frequency_rows = cursor.fetchall()

    # get the pitch details
    cursor.execute(
        """SELECT * FROM pitch_details 
        WHERE pitch_family != 'fastball' 
        ORDER BY id"""
    )  # pitch details now in cursor

    # create x and y
    x, y = [], []

    logger.info("Building the output lists")

    for j, row in enumerate(cursor):
        season = row["season"]

        temp_gamestate = data.GameState(
            row["inning"],
            row["score_differential"],
            row["ball_count"],
            row["strike_count"],
            row["out_count"],
            row["pitcher_hand"],
            row["batter_hand"],
            (
                row["is_runner_on_first"],
                row["is_runner_on_second"],
                row["is_runner_on_third"],
            ),
        )

        temp_batterdata = data.BatterData(*check_batter_cache(row["batter_id"], season))

        if (
            frequency_rows and frequency_rows[-1]["id"] == row["id"]
        ):  # take pitcher data
            pitcher = frequency_rows.pop()
            temp_pitcherdata = data.PitcherData(
                pitcher["fastball_frequency"],
                pitcher["breaking_frequency"],
                pitcher["offspeed_frequency"],
                pitcher["knuckleball_frequency"],
            )
        else:  # fallback to defaults
            temp_pitcherdata = data.PitcherData(
                *pitcher_cache[(season, (row["ball_count"], row["strike_count"]))]
            )

        past_pitches = []

        for i in range(3):
            past_pitches.append(
                data.PastPitch(
                    *db.get_pitch_for_past_pitches(
                        row["pitch_id"] - (i + 1), row["at_bat_id"], row["game_id"]
                    )
                )
            )

        x.append(
            tuple(
                data.PitchData(
                    temp_gamestate, temp_pitcherdata, temp_batterdata, past_pitches
                )
            )
        )

        y.append(y_map[row["pitch_family"]])

        if j % 50_000 == 0:
            logger.info("Completed %s Rows", j)

    logger.info("Saving to %s and %s", args.x_location, args.y_location)
    numpy.save(args.x_location, numpy.array(x))
    numpy.save(args.y_location, numpy.array(y))


if __name__ == "__main__":
    sys.exit(main())
