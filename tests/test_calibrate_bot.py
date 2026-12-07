"""Checks for udr.calibrate and the udr.bot helpers that need no trained model.

    python -m pytest tests
"""
import torch

from udr.bot import card, choices_keyboard, verdict_keyboard
from udr.calibrate import ece, fit_temperature, pick_threshold
from udr.common import load_dishes


def overconfident(n=4000, c=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, c, (n,), generator=g)
    logits = torch.randn(n, c, generator=g)
    logits[torch.arange(n), y] += 1.5
    return logits * 5, y  # scaled up: softmax far too sure of itself


def test_temperature_reduces_ece_and_keeps_ranking():
    logits, y = overconfident()
    t = fit_temperature(logits, y)
    before, after = logits.softmax(1), (logits / t).softmax(1)
    assert t > 2
    assert ece(after, y) < ece(before, y) / 2
    assert torch.equal(before.argmax(1), after.argmax(1))


def test_threshold_is_lowest_that_meets_target():
    logits, y = overconfident()
    conf, pred = (logits / fit_temperature(logits, y)).softmax(1).max(1)
    correct = pred == y
    for target in (0.8, 0.95):
        t = pick_threshold(conf, correct, target)
        assert correct[conf >= t].float().mean() >= target - 1e-6
        lower = conf[conf < t]
        if len(lower):  # one step lower breaks the target
            assert correct[conf >= lower.max()].float().mean() < target


def test_threshold_when_target_unreachable():
    assert pick_threshold(torch.tensor([0.9, 0.8]), torch.tensor([False, False]), 0.9) == 1.0


class FakeRec:
    dishes = load_dishes()


def test_card():
    dish = FakeRec.dishes[0]
    assert "Ishonch: 87%" in card(dish, 0.87, False)
    assert "Ishonch" not in card(dish, None, True)
    assert "o'quv rasmlari yo'q" in card(dish, 0.5, True)


def test_callback_data_fits_telegram_limit():
    last = len(FakeRec.dishes) - 1
    kb = verdict_keyboard(last, [last - 1, last - 2, last - 3, last - 4])
    assert all(len(b.callback_data.encode()) <= 64 for row in kb.inline_keyboard for b in row)
    kb = choices_keyboard(FakeRec(), [0, 5, last], 3, send_card=True)
    assert [b.callback_data for row in kb.inline_keyboard for b in row] == \
        ["set:3:0:1", "set:3:5:1", f"set:3:{last}:1", "none:3", "notfood:3"]


def stub_recognizer(logits, food, temperature=1.0, threshold=0.4):
    """Recognizer without a backbone: fixed head output and food probability."""
    from udr.predict import Recognizer

    rec = Recognizer.__new__(Recognizer)
    rec.dishes = FakeRec.dishes[: len(logits)]
    rec.temperature, rec.threshold = temperature, threshold
    rec.embed = lambda images, gate=False: torch.zeros(1, 4)
    rec.head = lambda x: torch.tensor([logits])
    rec.food_probability = lambda x: torch.tensor([food])
    return rec


def test_verdicts():
    sure, flat = [8.0, 0.0, 0.0], [1.0, 0.9, 0.8]
    assert stub_recognizer(sure, 0.9).predict(None, k=3)["verdict"] == "ok"
    assert stub_recognizer(flat, 0.9).predict(None, k=3)["verdict"] == "unsure"
    assert stub_recognizer(sure, 0.2).predict(None, k=3)["verdict"] == "not_food"
    # a high temperature flattens a sure answer below the threshold
    out = stub_recognizer(sure, 0.9, temperature=20, threshold=0.6).predict(None, k=3)
    assert out["verdict"] == "unsure" and out["top"][0][0].id == FakeRec.dishes[0].id


def test_every_dish_has_uzbek_recipe_line_and_bot_shows_it():
    for dish in FakeRec.dishes:
        assert dish.how_uz.strip(), dish.id
        assert dish.how_uz != dish.how, dish.id
    plov = next(d for d in FakeRec.dishes if d.id == "plov")
    assert f"Tayyorlanishi: {plov.how_uz}" in card(plov, 0.9, False)
