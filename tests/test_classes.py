import pytest

from ddd.model import STATE_FARM, class_info
from ddd.server import make_hello

STATE_FARM_LABELS = ["Safe driving", "Texting, right hand", "On the phone, right hand", "Texting, left hand",
                     "On the phone, left hand", "Operating the radio", "Drinking", "Reaching behind", "Hair and makeup",
                     "Talking to passenger"]
SEVEN = ["attentive", "phone", "eat_drink", "groom", "away", "yawn", "no_driver"]


def test_state_farm_model_keeps_todays_names_and_colours():
    info = class_info({"classes": STATE_FARM, "labels": STATE_FARM_LABELS})
    assert info["classes"] == STATE_FARM and info["labels"] == STATE_FARM_LABELS
    assert info["short"] == ["Safe", "Texting, R", "Phone, R", "Texting, L", "Phone, L", "Radio", "Drinking", "Reaching",
                             "Hair, makeup", "Passenger"]
    # app.js: ok -> --safe, phone -> --phone, the five warn classes -> --radio, --drink, --reach, --hair-c, --passenger
    assert info["tones"] == ["ok", "phone", "phone", "phone", "phone", "warn", "warn", "warn", "warn", "warn"]
    assert class_info({"labels": STATE_FARM_LABELS}) == info   # no `classes`: c0..c9


def test_seven_class_model_defaults():
    labels = ["Attentive", "Phone", "Eating or drinking", "Grooming", "Looking away", "Yawning", "No driver"]
    info = class_info({"classes": SEVEN, "labels": labels})
    assert info["short"] == labels
    assert info["tones"] == ["ok", "phone", "warn", "warn", "warn", "warn", "idle"]


def test_given_short_and_tones_win_and_must_fit():
    meta = {"classes": ["safe", "phone"], "labels": ["Safe", "Phone"], "short": ["S", "P"], "tones": ["ok", "warn"]}
    assert class_info(meta)["short"] == ["S", "P"] and class_info(meta)["tones"] == ["ok", "warn"]
    with pytest.raises(ValueError):
        class_info({**meta, "tones": ["ok"]})
    with pytest.raises(ValueError):
        class_info({**meta, "tones": ["ok", "loud"]})


def test_hello_carries_the_class_list():
    h = make_hello({"model": "m", "classes": SEVEN, "labels": SEVEN}, {}, {}, None)
    assert h["classes"] == SEVEN and h["labels"] == SEVEN and h["short"] == SEVEN and len(h["tones"]) == 7
