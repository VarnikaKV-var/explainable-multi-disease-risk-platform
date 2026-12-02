from src import agent


def test_diabetes_sentence():
    p = agent.parse("45 year old woman, glucose 150, BMI 31, blood pressure 82/80, insulin 120, two pregnancies", "heart")
    assert p.disease == "diabetes" and p.guessed
    v = p.values
    assert v["Age"] == 45 and v["Glucose"] == 150 and v["BMI"] == 31.0 and v["Insulin"] == 120
    assert v["BloodPressure"] == 80 and v["Pregnancies"] == 2


def test_heart_sentence():
    p = agent.parse("58 year old man with atypical angina, BP 150/90, cholesterol 260, max heart rate 140, "
                    "exercise induced angina")
    v = p.values
    assert p.disease == "heart" and v["age"] == 58 and v["sex"] == 1 and v["cp"] == 1
    assert v["trestbps"] == 150 and v["chol"] == 260 and v["thalach"] == 140 and v["exang"] == 1


def test_liver_sentence_keeps_bilirubins_apart():
    p = agent.parse("52 year old female, total bilirubin 2.4, direct bilirubin 1.1, ALT 90, AST 110, albumin 2.9")
    v = p.values
    assert p.disease == "liver" and v["Gender"] == 0 and v["Age"] == 52
    assert v["Total_Bilirubin"] == 2.4 and v["Direct_Bilirubin"] == 1.1
    assert v["Alamine_Aminotransferase"] == 90 and v["Aspartate_Aminotransferase"] == 110 and v["Albumin"] == 2.9


def test_out_of_range_is_ignored_with_warning():
    p = agent.parse("diabetes, glucose 900, age 40")
    assert "Glucose" not in p.values and p.warnings and p.values["Age"] == 40


def test_negation_and_bmi_from_height_weight():
    assert agent.parse("heart patient, no exercise induced angina").values["exang"] == 0
    assert agent.parse("diabetes, weight 80 kg height 170 cm").values["BMI"] == 27.7


def test_gibberish_and_empty():
    assert agent.parse("hello there", "liver").disease == "liver"
    assert agent.parse("", "heart").values == {}
    assert "couldn't find" in agent.describe(agent.parse("hello"))
