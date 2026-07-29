from dataclasses import dataclass

import data
import numpy as np


@dataclass
class ModelData:
    game_state: data.GameState
    pitcher_fastball_data: data.PitcherData
    pitcher_other_data: data.PitcherData
    batter_data: data.BatterData
    past_pitches: list[data.PastPitch]

    def model_one_object(self):
        return np.array(
            [
                data.PitchData(
                    self.game_state,
                    self.pitcher_fastball_data,
                    self.batter_data,
                    self.past_pitches,
                )
            ]
        )

    def model_two_object(self):
        return np.array(
            [
                data.PitchData(
                    self.game_state,
                    self.pitcher_other_data,
                    self.batter_data,
                    self.past_pitches,
                )
            ]
        )
