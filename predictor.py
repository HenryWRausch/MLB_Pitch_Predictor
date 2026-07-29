import model_data
from xgboost import XGBClassifier


class Predictor:
    def __init__(
        self,
        model_one: str = "pitch_predictor\\models\\model_one.json",
        model_two: str = "pitch_predictor\\models\\model_two.json",
    ):
        self.model_one = XGBClassifier()
        self.model_one.load_model(model_one)

        self.model_two = XGBClassifier()
        self.model_two.load_model(model_two)

    def make_prediction(self, input: model_data.ModelData):
        y_map = {0: "offspeed", 1: "breaking", 2: "knuckleball"}
        pred_class = self.model_one.predict(input.model_one_object())[0]

        if pred_class:  # 1 if fastball, 0 if not
            return "fastball"

        else:
            return y_map[self.model_two.predict(input.model_two_object())[0]]
