from src import history_db as db

RES = {"probability": 0.42, "risk": "Medium", "top_factors": [{"feature": "Age", "value": 35, "shap": 0.1, "effect": "increases risk"}]}


def test_save_and_list(tmp_path):
    p = tmp_path / "h.db"
    i = db.save_prediction("diabetes", {"Age": 35}, RES, "Case 1", path=p)
    rows = db.list_predictions(path=p)
    assert len(rows) == 1 and rows[0]["id"] == i
    assert rows[0]["inputs"] == {"Age": 35} and rows[0]["risk"] == "Medium" and rows[0]["label"] == "Case 1"


def test_filter_delete_clear(tmp_path):
    p = tmp_path / "h.db"
    a = db.save_prediction("diabetes", {"Age": 1}, RES, path=p)
    db.save_prediction("heart", {"age": 2}, RES, path=p)
    assert len(db.list_predictions("heart", path=p)) == 1
    assert db.delete_predictions([a], path=p) == 1
    assert len(db.list_predictions(path=p)) == 1
    assert db.clear_all(path=p) == 1 and db.list_predictions(path=p) == []


def test_numpy_values_serialise(tmp_path):
    import numpy as np
    p = tmp_path / "h.db"
    db.save_prediction("liver", {"Age": np.int64(40)}, {"probability": np.float32(.3), "risk": "Low",
                       "top_factors": [{"feature": "x", "value": np.float64(1.5), "shap": np.float32(.1), "effect": "e"}]}, path=p)
    assert db.list_predictions(path=p)[0]["inputs"]["Age"] == 40
