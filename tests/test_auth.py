from src import auth, history_db as db

RES = {"probability": 0.5, "risk": "Medium", "top_factors": []}


def test_signup_login_and_wrong_password(tmp_path):
    p = tmp_path / "a.db"
    ok, user = auth.create_user("Asha", "Asha@Example.com", "secret123", path=p)
    assert ok and user["email"] == "asha@example.com"
    assert auth.authenticate("ASHA@example.com", "secret123", path=p)["id"] == user["id"]
    assert auth.authenticate("asha@example.com", "wrong-pass1", path=p) is None
    assert auth.authenticate("nobody@example.com", "secret123", path=p) is None


def test_duplicate_email_and_validation(tmp_path):
    p = tmp_path / "a.db"
    assert auth.create_user("Asha", "a@b.com", "secret123", path=p)[0]
    ok, msg = auth.create_user("Other", "A@b.com", "secret123", path=p)
    assert not ok and "already exists" in msg
    for bad in [("A", "a@b.com", "secret123"), ("Asha", "not-an-email", "secret123"),
                ("Asha", "x@y.com", "short1"), ("Asha", "x@y.com", "onlyletters")]:
        assert not auth.create_user(*bad, path=p)[0]


def test_password_is_not_stored_in_plain_text(tmp_path):
    p = tmp_path / "a.db"
    auth.create_user("Asha", "a@b.com", "secret123", path=p)
    raw = p.read_bytes()
    assert b"secret123" not in raw


def test_history_is_private_per_user(tmp_path):
    p = tmp_path / "a.db"
    u1 = auth.create_user("One", "one@x.com", "password1", path=p)[1]["id"]
    u2 = auth.create_user("Two", "two@x.com", "password2", path=p)[1]["id"]
    r1 = db.save_prediction("diabetes", {"Age": 1}, RES, path=p, user_id=u1)
    db.save_prediction("heart", {"age": 2}, RES, path=p, user_id=u2)
    assert [r["id"] for r in db.list_predictions(path=p, user_id=u1)] == [r1]
    assert db.delete_predictions([r1], path=p, user_id=u2) == 0   # cannot delete someone else's record
    assert db.clear_all(path=p, user_id=u2) == 1
    assert len(db.list_predictions(path=p, user_id=u1)) == 1
