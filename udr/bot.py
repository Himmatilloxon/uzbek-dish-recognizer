"""Telegram bot: send a photo of a dish, get its name, calories and ingredients.

    $env:TG_BOT_TOKEN = "123456:ABC..."     # from @BotFather
    python -m udr.bot

Every answer carries feedback buttons. When the user confirms or corrects a dish, the photo is saved to
data/bot_feedback/photos/<dish id>/ and a row is added to data/bot_feedback/feedback.csv, so the folder
can be scored with `udr.eval_folder` or copied into data/extra/ for the next retrain. Nothing is stored
for photos without feedback. The Telegram user id is stored only as a salted hash.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import html
import io
import logging
import os
from datetime import datetime, timezone

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from PIL import Image

from .common import released_backbone, DATA, DEFAULT_BACKBONE, Dish
from .predict import Recognizer

FEEDBACK_DIR = DATA / "bot_feedback"
FEEDBACK_CSV = FEEDBACK_DIR / "feedback.csv"
UNKNOWN = "_unknown"  # folder for photos the user says show a dish outside the catalogue
NOT_FOOD = "_not_food"  # folder for photos the user says show no food; kept apart from unknown dishes

START = (
    "Assalomu alaykum! Taom rasmini yuboring, men uning nomini, taxminiy kaloriyasini va tarkibini aytaman.\n\n"
    "Men {n} ta o'zbek taomini taniyman. Javobdan keyin «To'g'ri» yoki «Noto'g'ri» tugmasini bossangiz, "
    "rasm modelni yaxshilash uchun saqlanadi. Tugma bosilmasa, rasm saqlanmaydi."
)


def fmt_pct(p: float) -> str:
    return f"{p * 100:.0f}%"


def card(dish: Dish, p: float | None, zero_shot: bool) -> str:
    """Dish name, calories and ingredients; p=None leaves out the confidence (dish chosen by the user)."""
    e = lambda s: html.escape(s, quote=False)  # Telegram HTML needs only < > & escaped
    lines = [f"<b>{e(dish.uz)}</b>", f"{e(dish.ru)} · {e(dish.en)}"]
    if p is not None:
        lines.append(f"Ishonch: {fmt_pct(p)}")
    lines += [
        "",
        f"Energiya: ~{dish.kcal} kkal / 100 g",
        f"Odatiy porsiya: ~{dish.serving_g} g, taxminan {dish.kcal_serving} kkal",
        f"Tarkibi: {e(', '.join(dish.ingredients))}",
        f"Tayyorlanishi: {e(dish.how_uz or dish.how)}",
    ]
    if zero_shot:
        lines += ["", "<i>Bu taom uchun hali o'quv rasmlari yo'q, javob faqat tavsif bo'yicha (taxminiy).</i>"]
    lines += ["", "<i>Kaloriya — standart retsept bo'yicha o'rtacha qiymat, aynan shu likopcha o'lchovi emas.</i>"]
    return "\n".join(lines)


# callback data (Telegram allows 64 bytes), dish numbers are indices into rec.dishes:
#   ok:<pred>                 the predicted dish is right
#   no:<pred>:<i>,<i>,...     it is wrong, show these alternatives
#   set:<pred>:<i>:<card>     the user picked dish i; card=1 also sends its dish card ("unsure" answers had none)
#   none:<pred>               the dish is not in the catalogue
#   notfood:<pred>            the photo shows no food

def choices_keyboard(rec: Recognizer, choices: list[int], pred: int, send_card: bool) -> InlineKeyboardMarkup:
    rows = [[InlineKeyboardButton(text=rec.dishes[i].uz, callback_data=f"set:{pred}:{i}:{int(send_card)}")]
            for i in choices]
    rows.append([InlineKeyboardButton(text="Ro'yxatda yo'q", callback_data=f"none:{pred}"),
                 InlineKeyboardButton(text="Taom emas", callback_data=f"notfood:{pred}")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def verdict_keyboard(pred: int, alternatives: list[int]) -> InlineKeyboardMarkup:
    alt = ",".join(map(str, alternatives))
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="✅ To'g'ri", callback_data=f"ok:{pred}"),
        InlineKeyboardButton(text="❌ Noto'g'ri", callback_data=f"no:{pred}:{alt}"),
    ]])


def photo_of(msg: Message | None):
    """The photo (or image sent as a file) in a message, or None."""
    if msg is None:
        return None
    if msg.photo:
        return msg.photo[-1]
    if msg.document and (msg.document.mime_type or "").startswith("image/"):
        return msg.document
    return None


def user_hash(user_id: int) -> str:
    salt = os.environ.get("UDR_BOT_SALT", "udr")
    return hashlib.sha256(f"{salt}:{user_id}".encode()).hexdigest()[:12]


def build_router(rec: Recognizer) -> Router:
    router = Router()
    index = {d.id: i for i, d in enumerate(rec.dishes)}
    lock = asyncio.Lock()  # one photo at a time through the model

    async def download(bot: Bot, file) -> bytes:
        buf = io.BytesIO()
        await bot.download(file, destination=buf)
        return buf.getvalue()

    async def predict(data: bytes) -> dict:
        async with lock:
            return await asyncio.to_thread(rec.predict, Image.open(io.BytesIO(data)), 5)

    @router.message(CommandStart())
    @router.message(Command("help"))
    async def start(message: Message):
        await message.answer(START.format(n=len(rec.dishes)))

    @router.message(F.photo | F.document)
    async def on_photo(message: Message, bot: Bot):
        file = photo_of(message)
        if file is None:
            await message.reply("Iltimos, rasm yuboring (jpg yoki png).")
            return
        await bot.send_chat_action(message.chat.id, "typing")
        out = await predict(await download(bot, file))
        top = [index[d.id] for d, _ in out["top"]]
        dish, p = out["top"][0]
        pred = top[0]
        if out["verdict"] == "not_food":
            # about 3 % of real dish photos land here too (CAFD val), so still offer the best guesses
            await message.reply(
                "Bu rasmda taom ko'rinmayapti. Taomni yaqinroqdan, yorug' joyda suratga oling.\n"
                "Agar bu taom bo'lsa, qaysi biri?",
                reply_markup=choices_keyboard(rec, top, pred, send_card=True),
            )
        elif out["verdict"] == "unsure":
            await message.reply(
                "Aniq ayta olmayman: bu taom ro'yxatimda bo'lmasligi yoki likopchada bir nechta taom bo'lishi mumkin.\n"
                "Qaysi biri to'g'ri? Tanlasangiz, keyingi safar yaxshiroq taniyman.",
                reply_markup=choices_keyboard(rec, top, pred, send_card=True),
            )
        else:
            await message.reply(card(dish, p, dish.id not in rec.trained), reply_markup=verdict_keyboard(pred, top[1:]))
        logging.info("photo from %s: %s %.2f (%s)", user_hash(message.from_user.id), dish.id, p, out["verdict"])

    @router.message()
    async def other(message: Message):
        await message.answer("Taom rasmini yuboring.")

    def original(query: CallbackQuery):
        """The user's photo that the answer replied to; None once Telegram no longer serves the message."""
        return photo_of(query.message.reply_to_message) if isinstance(query.message, Message) else None

    async def save(query: CallbackQuery, bot: Bot, pred: int, label: str) -> bool:
        file = original(query)
        if file is None:
            return False
        data = await download(bot, file)
        folder = FEEDBACK_DIR / "photos" / label
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{file.file_unique_id}.jpg"
        Image.open(io.BytesIO(data)).convert("RGB").save(path, quality=92)
        new = not FEEDBACK_CSV.exists()
        with FEEDBACK_CSV.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "file", "predicted", "label", "user"])
            w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        path.relative_to(FEEDBACK_DIR).as_posix(), rec.dishes[pred].id, label,
                        user_hash(query.from_user.id)])
        return True

    async def finish(query: CallbackQuery, ok: bool, text: str):
        if not ok:
            await query.answer("Asl rasm topilmadi, saqlanmadi.")
            return
        await query.message.edit_reply_markup(reply_markup=None)
        await query.answer(text)

    @router.callback_query(F.data.startswith("ok:"))
    async def on_ok(query: CallbackQuery, bot: Bot):
        pred = int(query.data.split(":")[1])
        await finish(query, await save(query, bot, pred, rec.dishes[pred].id), "Rahmat! Rasm saqlandi.")

    @router.callback_query(F.data.startswith("no:"))
    async def on_no(query: CallbackQuery):
        if original(query) is None:
            await query.answer("Asl rasm topilmadi.")
            return
        _, pred, alt = query.data.split(":")
        choices = [int(i) for i in alt.split(",") if i]
        await query.message.edit_reply_markup(reply_markup=choices_keyboard(rec, choices, int(pred), send_card=False))
        await query.answer("Qaysi taom ekanini tanlang.")

    @router.callback_query(F.data.startswith("set:"))
    async def on_set(query: CallbackQuery, bot: Bot):
        _, pred, label, send_card = query.data.split(":")
        dish = rec.dishes[int(label)]
        ok = await save(query, bot, int(pred), dish.id)
        await finish(query, ok, f"Rahmat! «{dish.uz}» deb saqlandi.")
        if ok and send_card == "1":
            await query.message.reply(card(dish, None, dish.id not in rec.trained))

    @router.callback_query(F.data.startswith("none:"))
    async def on_none(query: CallbackQuery, bot: Bot):
        pred = int(query.data.split(":")[1])
        await finish(query, await save(query, bot, pred, UNKNOWN),
                     "Rahmat! Bu taomni ro'yxatga qo'shish uchun rasm saqlandi.")

    @router.callback_query(F.data.startswith("notfood:"))
    async def on_not_food(query: CallbackQuery, bot: Bot):
        pred = int(query.data.split(":")[1])
        await finish(query, await save(query, bot, pred, NOT_FOOD), "Rahmat! Rasm saqlandi.")

    return router


async def run(token: str, rec: Recognizer):
    bot = Bot(token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    dp.include_router(build_router(rec))
    await dp.start_polling(bot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=released_backbone())
    ap.add_argument("--frozen", action="store_true", help="use the frozen-backbone head even if a fine-tuned model exists")
    args = ap.parse_args()
    token = os.environ.get("TG_BOT_TOKEN")
    if not token:
        raise SystemExit("set TG_BOT_TOKEN to the token from @BotFather")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rec = Recognizer(args.backbone, finetuned=False if args.frozen else None)
    cal = f"calibrated, threshold {rec.threshold:.2f}" if rec.calibration else "NOT calibrated (run udr.calibrate)"
    logging.info("model: %s, %d dishes, %s", rec.kind, len(rec.dishes), cal)
    asyncio.run(run(token, rec))


if __name__ == "__main__":
    main()
