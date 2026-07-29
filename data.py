from dataclasses import dataclass

# inning - 1
# score differential - 1
# balls - 1
# strikes - 1
# outs - 1

# pitcher data - 4
# pitch frequency for major families:
# Fastballs, Breaking Balls, Offspeed, and Knuckleballs

# previous N pitches - N * (7)
# type
# Fastballs, Breaking Balls, Offspeed, and Knuckleballs
# outcome -> statcast result
# ball
# strike
# contact
# flag if it exists
# none

# batter data - 2
# BA
# SLG
# hand matchup - 4
# flags:
# right v right
# right v left
# left v left
# left v right
# requires pitcher and batter object to encode handedness


@dataclass
class GameState:
    # inning - 1
    # score differential - 1
    # balls - 1
    # strikes - 1
    # outs - 1

    # runners - 3
    # first
    # second
    # third

    # pitcher hand - 1
    # batter hand - 1

    inning: int
    score_differential: int
    balls: int
    strikes: int
    outs: int

    pitcher_hand: str
    batter_hand: str

    runners: tuple[bool, bool, bool]  # first, second, third

    def __iter__(self):
        return iter(
            [self.inning, self.score_differential, self.balls, self.strikes, self.outs]
            + list(self.runners)
        )


@dataclass
class PitcherData:
    # pitch frequency for major families:
    # Fastballs, Breaking Balls, Offspeed, and Knuckleballs

    fastball_frequency: float
    breaking_frequency: float
    offspeed_frequency: float
    knuckleball_frequency: float

    def __iter__(self):
        return iter(
            [
                self.fastball_frequency,
                self.breaking_frequency,
                self.offspeed_frequency,
                self.knuckleball_frequency,
            ]
        )


@dataclass
class BatterData:
    # BA
    # SLG

    batting_average: float
    slugging_average: float

    def __iter__(self):
        return iter([self.batting_average, self.slugging_average])


@dataclass
class PastPitch:
    # type
    # Fastballs, Breaking Balls, Offspeed, and Knuckleballs
    # outcome -> statcast result
    # ball
    # strike
    # contact
    # flag if it exists -> only needed in actual array
    # none

    pitch_type: (
        tuple[bool, bool, bool, bool] | None
    )  # fastball, breaking ball, offspeed, knuckleball

    outcome: tuple[bool, bool] | None  # ball, strike

    def __iter__(self):
        # Handles "Empty" flag
        if self.pitch_type is not None and self.outcome is not None:
            return iter(list(self.pitch_type) + list(self.outcome) + [False])
        else:
            return iter([False] * 6 + [True])


@dataclass
class PitchData:
    game_state: GameState
    pitcher_data: PitcherData
    batter_data: BatterData
    past_pitches: list[PastPitch]

    def __post_init__(self):
        self.hand_matchup = [
            self.game_state.pitcher_hand == "R" and self.game_state.batter_hand == "R",
            self.game_state.pitcher_hand == "R" and self.game_state.batter_hand == "L",
            self.game_state.pitcher_hand == "L" and self.game_state.batter_hand == "R",
            self.game_state.pitcher_hand == "L" and self.game_state.batter_hand == "L",
        ]

    def __iter__(self):
        res = (
            list(self.game_state)
            + list(self.pitcher_data)
            + list(self.batter_data)
            + self.hand_matchup
        )
        for pitch in self.past_pitches:
            res.extend(list(pitch))
        return iter(res)
