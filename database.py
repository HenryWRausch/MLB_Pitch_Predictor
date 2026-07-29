import sqlite3
from typing import Any

import data


class BaseballDatabase:
    def __init__(self, db_location: str = "baseball_database.db"):
        self.conn = sqlite3.connect(db_location)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.row_factory = sqlite3.Row
        self.create_db()

    def create_db(self):
        ddl_statements = (
            """CREATE TABLE IF NOT EXISTS batters (
                batter_id INTEGER NOT NULL,
                season INTEGER NOT NULL,
                batting_average REAL NOT NULL,
                slugging_average REAL NOT NULL,
                PRIMARY KEY (batter_id, season)
            );""",
            """CREATE TABLE IF NOT EXISTS pitchers (
                pitcher_id INTEGER NOT NULL,
                season INTEGER NOT NULL,
                fastball_frequency REAL NOT NULL,
                breaking_frequency REAL NOT NULL,
                offspeed_frequency REAL NOT NULL,
                knuckleball_frequency REAL NOT NULL,
                PRIMARY KEY (pitcher_id, season)
            );""",
            """CREATE TABLE IF NOT EXISTS pitch_details (
                id INTEGER PRIMARY KEY,
                season INTEGER NOT NULL,
                game_date TEXT NOT NULL,
                game_type TEXT NOT NULL,
                game_id INTEGER NOT NULL,
                at_bat_id INTEGER NOT NULL,
                pitch_id INTEGER NOT NULL,
                inning INTEGER NOT NULL,
                ball_count INTEGER NOT NULL,
                strike_count INTEGER NOT NULL,
                out_count INTEGER NOT NULL,
                is_runner_on_first INTEGER NOT NULL CHECK (is_runner_on_first IN (0, 1)),
                is_runner_on_second INTEGER NOT NULL CHECK (is_runner_on_second IN (0, 1)),
                is_runner_on_third INTEGER NOT NULL CHECK (is_runner_on_third IN (0, 1)),
                score_differential INTEGER NOT NULL,
                pitcher_hand TEXT NOT NULL,
                batter_hand TEXT NOT NULL,
                pitcher_id INTEGER NOT NULL,
                batter_id INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                pitch_type TEXT NOT NULL,
                FOREIGN KEY (pitcher_id, season) REFERENCES pitchers (pitcher_id, season),
                FOREIGN KEY (batter_id, season) REFERENCES batters (batter_id, season),
                UNIQUE (game_id, at_bat_id, pitch_id)
            );""",
        )

        cursor = self.conn.cursor()
        for ddl in ddl_statements:
            cursor.execute(ddl)
        self.conn.commit()
        cursor.close()

    def load_pitch_detail(
        self,
        season: int,
        game_date: int,
        game_type: str,
        game_id: int,
        at_bat_id: int,
        pitch_id: int,
        inning: int,
        ball_count: int,
        strike_count: int,
        out_count: int,
        is_runner_on_first: int,
        is_runner_on_second: int,
        is_runner_on_third: int,
        score_differential: int,
        pitcher_hand: str,
        batter_hand: str,
        pitcher_id: int,
        batter_id: int,
        outcome: str,
        pitch_type: str,
    ):
        cursor = self.conn.cursor()

        query = """
                INSERT OR REPLACE INTO pitch_details (
                    season, game_date, game_type, game_id, at_bat_id, pitch_id, inning,
                    ball_count, strike_count, out_count,
                    is_runner_on_first, is_runner_on_second, is_runner_on_third,
                    score_differential, pitcher_hand, batter_hand,
                    pitcher_id, batter_id, outcome, pitch_type
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
        cursor.execute(
            query,
            (
                season,
                game_date,
                game_type,
                game_id,
                at_bat_id,
                pitch_id,
                inning,
                ball_count,
                strike_count,
                out_count,
                is_runner_on_first,
                is_runner_on_second,
                is_runner_on_third,
                score_differential,
                pitcher_hand,
                batter_hand,
                pitcher_id,
                batter_id,
                outcome,
                pitch_type,
            ),
        )
        self.conn.commit()
        cursor.close()

    def load_many_pitch_details(self, pitch_details: list) -> list:
        cursor = self.conn.cursor()
        failed = []

        query = """
                INSERT OR REPLACE INTO pitch_details (
                    season, game_date, game_type, game_id, at_bat_id, pitch_id, inning,
                    ball_count, strike_count, out_count,
                    is_runner_on_first, is_runner_on_second, is_runner_on_third,
                    score_differential, pitcher_hand, batter_hand,
                    pitcher_id, batter_id, outcome, pitch_type
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """

        try:
            cursor.executemany(query, pitch_details)
            self.conn.commit()

        except sqlite3.Error:
            # something has gone wrong, so go line by line
            self.conn.rollback()
            for pitch_detail in pitch_details:
                try:
                    self.load_pitch_detail(*pitch_detail)
                except sqlite3.Error as e:
                    failed.append((pitch_detail, e))

        finally:
            cursor.close()

        return failed

    def get_last_pitch(self) -> str:
        q = "SELECT MAX(game_date) FROM pitch_details"

        cursor = self.conn.cursor()
        cursor.execute(q)
        extract = cursor.fetchone()[0]
        cursor.close()

        return extract if extract is not None else "2015-01-01"

    def load_batter(
        self,
        batter_id: int,
        season: int,
        batting_average: float,
        slugging_average: float,
    ):
        cursor = self.conn.cursor()

        query = """
                INSERT OR REPLACE INTO batters (batter_id, season, batting_average, slugging_average)
                VALUES (?, ?, ?, ?)
                """
        cursor.execute(query, (batter_id, season, batting_average, slugging_average))
        self.conn.commit()
        cursor.close()

    def load_many_batters(self, batters: list) -> list:
        cursor = self.conn.cursor()
        failed = []

        query = """
                INSERT OR REPLACE INTO batters (batter_id, season, batting_average, slugging_average)
                VALUES (?, ?, ?, ?)
                """

        try:
            cursor.executemany(query, batters)
            self.conn.commit()

        except sqlite3.Error:
            # something has gone wrong, so go line by line
            self.conn.rollback()
            for batter in batters:
                try:
                    self.load_batter(*batter)
                except sqlite3.Error as e:
                    failed.append((batter, e))

        finally:
            cursor.close()

        return failed

    def extract_batter(self, batter_id: int, season: int) -> data.BatterData | None:
        query = """
                SELECT batting_average,
                    slugging_average
                FROM batters
                WHERE batter_id = ?
                    AND season = ?
                """

        cursor = self.conn.cursor()
        cursor.execute(query, (batter_id, season))
        extract = cursor.fetchone()
        cursor.close()

        return (
            data.BatterData(*extract) if extract else None
        )  # searching by pk there can only be one at most

    def get_most_recent_batter_date(self) -> int:
        query = """
                SELECT MAX(season)
                FROM batters
                """

        cursor = self.conn.cursor()
        cursor.execute(query)
        extract = cursor.fetchone()[0]
        cursor.close()

        return extract if extract is not None else 2015

    def load_pitcher(
        self,
        pitcher_id: int,
        season: int,
        fastball_frequency: float,
        breaking_frequency: float,
        offspeed_frequency: float,
        knuckleball_frequency: float,
    ):
        query = """
                INSERT OR REPLACE INTO pitchers (pitcher_id,
                season,
                fastball_frequency,
                breaking_frequency,
                offspeed_frequency,
                knuckleball_frequency)
                VALUES (?, ?, ?, ?, ?, ?)
                """

        cursor = self.conn.cursor()
        cursor.execute(
            query,
            (
                pitcher_id,
                season,
                fastball_frequency,
                breaking_frequency,
                offspeed_frequency,
                knuckleball_frequency,
            ),
        )

        self.conn.commit()
        cursor.close()

    def load_many_pitchers(self, pitchers: list) -> list:
        cursor = self.conn.cursor()
        failed = []

        query = """
                INSERT OR REPLACE INTO pitchers (pitcher_id,
                season,
                fastball_frequency,
                breaking_frequency,
                offspeed_frequency,
                knuckleball_frequency)
                VALUES (?, ?, ?, ?, ?, ?)
                """

        try:
            cursor.executemany(query, pitchers)
            self.conn.commit()

        except sqlite3.Error:
            # something has gone wrong, so go line by line
            self.conn.rollback()
            for pitcher in pitchers:
                try:
                    self.load_pitcher(*pitcher)
                except sqlite3.Error as e:
                    failed.append((pitcher, e))

        finally:
            cursor.close()

        return failed

    def get_most_recent_pitcher_date(self) -> int:
        query = """
                SELECT MAX(season)
                FROM pitchers
                """

        cursor = self.conn.cursor()
        cursor.execute(query)
        extract = cursor.fetchone()[0]
        cursor.close()

        return extract if extract is not None else 2015

    def populate_pitch_family(self):
        def add_pitch_family_column():
            cursor = self.conn.cursor()
            cursor.execute("ALTER TABLE pitch_details ADD COLUMN pitch_family TEXT")
            self.conn.commit()
            cursor.close()

        PITCH_TYPE_TO_FAMILY = {
            "FF": "fastball",
            "SI": "fastball",
            "FC": "fastball",
            "FA": "fastball",  # generic/unspecified fastball
            "SL": "breaking",
            "ST": "breaking",
            "SV": "breaking",
            "SC": "breaking",  # screwball
            "KC": "breaking",  # knuckle curve
            "CS": "breaking",  # slow curve
            "CU": "breaking",
            "CH": "offspeed",
            "FS": "offspeed",
            "FO": "offspeed",  # forkball
            "EP": "offspeed",  # eephus
            "KN": "knuckleball",
        }

        add_pitch_family_column()

        cursor = self.conn.cursor()
        for pitch_type, family in PITCH_TYPE_TO_FAMILY.items():
            cursor.execute(
                "UPDATE pitch_details SET pitch_family = ? WHERE pitch_type = ?",
                (family, pitch_type),
            )
        self.conn.commit()
        cursor.close()

    def get_batter_by_season_id(self, season: int, id: int):
        q = """SELECT batting_average, slugging_average
            FROM batters
            WHERE season = ?
            AND batter_id = ?"""

        cursor = self.conn.cursor()
        cursor.execute(q, (season, id))

        try:
            return cursor.fetchone()  # there will only be one due to pk
        finally:
            cursor.close()

    def get_pitcher_by_season_id(self, season: int, id: int):
        q = """SELECT fastball_frequency,
                breaking_frequency,
                offspeed_frequency,
                knuckleball_frequency
            FROM pitchers
            WHERE season = ?
            AND pitcher_id = ?"""

        cursor = self.conn.cursor()
        cursor.execute(q, (season, id))

        try:
            return cursor.fetchone()  # there will only be one due to pk
        finally:
            cursor.close()

    def get_pitcher_averages(self):
        q = """SELECT season, 
                AVG(fastball_frequency),
                AVG(breaking_frequency),
                AVG(offspeed_frequency),
                AVG(knuckleball_frequency)
                FROM pitchers
                GROUP BY season"""

        cursor = self.conn.cursor()
        cursor.execute(q)

        try:
            return cursor.fetchall()
        finally:
            cursor.close()

    def get_batter_averages(self):
        q = """SELECT season, 
                AVG(batting_average),
                AVG(slugging_average)
                FROM batters
                GROUP BY season"""

        cursor = self.conn.cursor()
        cursor.execute(q)

        try:
            return cursor.fetchall()
        finally:
            cursor.close()

    def get_all_pitches(self, pitch_family=None):
        q = """SELECT season, game_date, game_type, game_id, 
                    at_bat_id, pitch_id, inning,
                    ball_count, strike_count, out_count,
                    is_runner_on_first, is_runner_on_second, is_runner_on_third,
                    score_differential, pitcher_hand, batter_hand,
                    pitcher_id, batter_id, outcome, pitch_type, pitch_family
                FROM pitch_details
                WHERE pitch_family"""

        if pitch_family:
            q += f" = {pitch_family}"

        else:
            q += " IS NOT NULL"

        cursor = self.conn.cursor()
        cursor.execute(q)

        try:
            return cursor.fetchall()
        finally:
            cursor.close()

    def get_pitch_for_past_pitches(
        self, pitch_id, at_bat_id, game_id
    ) -> tuple[None, None] | tuple[tuple[Any, Any, Any, Any], tuple[Any, Any]]:
        q = """SELECT pitch_family, outcome
                FROM pitch_details
                WHERE game_id = ?
                AND at_bat_id = ?
                AND pitch_id = ?
                """

        cursor = self.conn.cursor()
        cursor.execute(q, (game_id, at_bat_id, pitch_id))

        res = cursor.fetchone()
        cursor.close()

        if res is None:
            return None, None

        else:
            pitch_type = res[0]
            outcome = res[1]
            return (
                pitch_type == "fastball",
                pitch_type == "breaking",
                pitch_type == "offspeed",
                pitch_type == "knuckleball",
            ), (outcome == "S", outcome == "B")

    def run_query(self, q: str):
        cursor = self.conn.cursor()

        cursor.execute(q)
        self.conn.commit()

        return cursor.fetchall()


if __name__ == "__main__":
    db = BaseballDatabase()
