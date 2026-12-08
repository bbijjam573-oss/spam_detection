from collections import Counter, defaultdict
from pathlib import Path
import math

from aiohttp import web

MESSAGES = [
    ("ham", "Hey are we still meeting for lunch today"),
    ("ham", "Can you call me when you get home"),
    ("ham", "I will be there in ten minutes"),
    ("ham", "Thanks for helping me with the assignment"),
    ("ham", "The meeting has moved to room four"),
    ("ham", "Please remember to bring your notebook"),
    ("ham", "Are you free to study after class"),
    ("ham", "Mom said dinner is ready"),
    ("ham", "I sent you the notes from today's lecture"),
    ("ham", "See you at the library this evening"),
    ("ham", "Could you pick up some milk on your way"),
    ("ham", "Happy birthday hope you have a great day"),
    ("ham", "The bus is running a little late"),
    ("ham", "What time does your class finish"),
    ("ham", "I have submitted the project report"),
    ("ham", "Let's watch a movie this weekend"),
    ("ham", "Your appointment is scheduled for Monday"),
    ("ham", "Can you share the lecture slides with me"),
    ("ham", "I am waiting outside the main gate"),
    ("ham", "Don't forget our group presentation tomorrow"),
    ("ham", "Lunch was great thank you"),
    ("ham", "I will email the document tonight"),
    ("ham", "The train arrives at six thirty"),
    ("ham", "Would you like coffee before class"),
    ("ham", "Please send me the address"),
    ("ham", "We have a quiz in the next lecture"),
    ("ham", "I am going to the grocery store"),
    ("ham", "Good luck with your exam today"),
    ("ham", "Can we reschedule our call for tomorrow"),
    ("ham", "Your book is on my desk"),
    ("ham", "I will meet you near the cafeteria"),
    ("ham", "The assignment deadline is Friday"),
    ("ham", "Thanks I received your message"),
    ("ham", "Are we still playing football this evening"),
    ("ham", "I need help understanding this chapter"),
    ("ham", "Please let the team know I am running late"),
    ("ham", "Dinner at seven works for me"),
    ("ham", "I left my keys in the classroom"),
    ("ham", "See you tomorrow morning"),
    ("ham", "Could you review my presentation"),
    ("spam", "Congratulations you have won a free prize call now"),
    ("spam", "Claim your cash reward now by clicking this link"),
    ("spam", "You are a winner claim your free gift today"),
    ("spam", "Urgent claim your exclusive bonus offer now"),
    ("spam", "Win a free phone call this number now"),
    ("spam", "Limited time offer get cash back today"),
    ("spam", "Free entry in a competition text WIN now"),
    ("spam", "Congratulations your prize is waiting claim now"),
    ("spam", "Get cheap loans apply today no credit check"),
    ("spam", "You have been selected for a free vacation"),
    ("spam", "Claim your reward before it expires call now"),
    ("spam", "Earn extra cash from home sign up today"),
    ("spam", "Exclusive deal buy now and save money"),
    ("spam", "Free tickets available reply YES to claim"),
    ("spam", "Your account won a bonus prize click here"),
    ("spam", "Act now to receive your free gift"),
    ("spam", "Special offer claim cash instantly today"),
    ("spam", "Winner call now to collect your reward"),
    ("spam", "Get a free entry and win big prizes"),
    ("spam", "Lowest rates guaranteed apply for a loan now"),
]


def tokenize(text):
    return [word.lower() for word in text.split() if any(ch.isalnum() for ch in word)]


def train(rows):
    labels = ("ham", "spam")
    class_counts = Counter()
    word_counts = {label: Counter() for label in labels}
    totals = Counter()
    vocabulary = set()
    for label, message in rows:
        class_counts[label] += 1
        for word in tokenize(message):
            vocabulary.add(word)
            word_counts[label][word] += 1
            totals[label] += 1
    return class_counts, word_counts, totals, vocabulary


MODEL = train(MESSAGES)


def predict(text):
    class_counts, word_counts, totals, vocabulary = MODEL
    total_docs = sum(class_counts.values())
    scores = {}
    for label in ("ham", "spam"):
        score = math.log(class_counts[label] / total_docs)
        for word in tokenize(text):
            score += math.log((word_counts[label][word] + 1) / (totals[label] + len(vocabulary)))
        scores[label] = score
    label = max(scores, key=scores.get)
    confidence = 1 / (1 + math.exp(scores["ham"] - scores["spam"]))
    return label, confidence


async def home(_request):
    return web.FileResponse(Path(__file__).with_name("index.html"))


async def classify(request):
    try:
        payload = await request.json()
    except (ValueError, Exception):
        raise web.HTTPBadRequest(text="Send a JSON object with a message field.")
    message = payload.get("message", "") if isinstance(payload, dict) else ""
    if not isinstance(message, str) or not message.strip():
        raise web.HTTPBadRequest(text="Please enter a message to analyze.")
    if len(message) > 2000:
        raise web.HTTPBadRequest(text="Keep the message under 2,000 characters.")
    label, confidence = predict(message.strip())
    return web.json_response({"label": label, "confidence": round(confidence if label == "spam" else 1 - confidence, 3)})


app = web.Application()
app.router.add_get("/", home)
app.router.add_post("/api/predict", classify)

if __name__ == "__main__":
    web.run_app(app, host="127.0.0.1", port=8080)
