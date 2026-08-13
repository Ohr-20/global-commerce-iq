from __future__ import annotations

from http.server import BaseHTTPRequestHandler
from pathlib import Path
import json
import re


DATA_PATH = Path(__file__).with_name("data.json")


def load_data() -> dict:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def money(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:.1f}K"
    return f"${value:,.0f}"


def answer_question(question: str, data: dict | None = None) -> dict:
    data = data or load_data()
    q = re.sub(r"[^a-z0-9 ]", " ", question.lower())
    countries = data["countries"]
    products = data["products"]
    recs = data["recommendations"]
    monthly = data["monthly"]

    if any(term in q for term in ("weakest margin", "lowest margin", "weak margin", "country margin")):
        rows = sorted(countries, key=lambda x: x["margin_pct"])[:3]
        return {
            "intent": "weak_margins",
            "answer": "The weakest country margins are " + ", ".join(f"{r['country']} ({r['margin_pct']:.1f}%)" for r in rows) + ".",
            "evidence": [f"{r['country']}: {money(r['revenue'])} revenue, {money(r['profit'])} profit" for r in rows],
            "action": "Inspect category mix, discounting, and fulfillment costs in these markets before increasing spend.",
        }
    if any(term in q for term in ("profit change", "profit fall", "profit drop", "profit increase", "why did profit")):
        latest, previous = monthly[-1], monthly[-2]
        change = latest["profit"] - previous["profit"]
        pct = change / previous["profit"] * 100 if previous["profit"] else 0
        direction = "increased" if change >= 0 else "decreased"
        return {
            "intent": "profit_change",
            "answer": f"Profit {direction} by {money(abs(change))} ({abs(pct):.1f}%) in the latest observed month.",
            "evidence": [f"Latest: {money(latest['profit'])}", f"Previous: {money(previous['profit'])}", f"Latest margin: {latest['margin_pct']:.1f}%"],
            "action": "Use the Profit Intelligence view to compare the movement with discount, return, and country-mix changes.",
        }
    if any(term in q for term in ("promote", "promotion", "best product", "products should")):
        eligible = [p for p in products if p["avg_rating"] >= 3.0 and p["return_rate"] <= 0.11]
        rows = sorted(eligible, key=lambda x: (x["margin_pct"], x["profit"]), reverse=True)[:3]
        return {
            "intent": "promote_products",
            "answer": "The strongest promotion candidates balance margin, rating, and return exposure: " + ", ".join(r["product_name"] for r in rows) + ".",
            "evidence": [f"{r['product_name']}: {r['margin_pct']:.1f}% margin, {r['avg_rating']:.2f}/5 rating, {r['return_rate']*100:.1f}% returns" for r in rows],
            "action": "Run a controlled campaign test and monitor incremental margin rather than revenue alone.",
        }
    if any(term in q for term in ("retention", "inactive", "inactivity", "customer risk", "churn")):
        rows = sorted(data["customer_risk"], key=lambda x: x["avg_inactivity_risk"], reverse=True)[:3]
        return {
            "intent": "customer_risk",
            "answer": "The model ranks " + ", ".join(r["customer_segment"] for r in rows) + " as the highest inactivity-risk segments.",
            "evidence": [f"{r['customer_segment']}: {r['avg_inactivity_risk']*100:.1f}% benchmark risk across {r['customers']:,} holdout customers" for r in rows],
            "action": "Treat this as an exploratory benchmark: the synthetic dataset has very little observed repeat behavior.",
        }
    if any(term in q for term in ("delivery", "fulfillment", "shipping", "warehouse")):
        rows = sorted(data["fulfillment"], key=lambda x: (x["avg_delivery_days"], x["support_rate"]), reverse=True)[:3]
        return {
            "intent": "delivery_risk",
            "answer": "The most exposed fulfillment lanes are " + ", ".join(f"{r['warehouse_location']} / {r['shipping_method']}" for r in rows) + ".",
            "evidence": [f"{r['warehouse_location']} / {r['shipping_method']}: {r['avg_delivery_days']:.1f} days, {r['support_rate']*100:.1f}% support rate" for r in rows],
            "action": "Review carrier SLAs and reroute volume from the highest-delay lanes where capacity allows.",
        }
    if any(term in q for term in ("biggest risk", "top risk", "business risk", "alerts", "recommendation")):
        rows = recs[:4]
        return {
            "intent": "business_risks",
            "answer": "The highest-priority issues are " + ", ".join(f"{r['type']} in {r['segment']}" for r in rows) + ".",
            "evidence": [r["evidence"] for r in rows],
            "action": "Start with the highest estimated impact and validate the intervention with an A/B or operational test.",
        }
    return {
        "intent": "help",
        "answer": "I can answer questions tied to the verified GlobalCommerceIQ analytics.",
        "evidence": [],
        "suggestions": [
            "Why did profit change?", "Which countries have the weakest margins?",
            "Which products should we promote?", "Which customers need retention attention?",
            "Where are delivery problems concentrated?", "What are the biggest business risks?",
        ],
        "action": "Choose one of the suggested questions.",
    }


def response_payload(view: str, data: dict) -> dict:
    allowed = {
        "overview": ["product", "model_context", "generated_at", "overview", "monthly", "countries", "categories", "recommendations", "methodology"],
        "profit": ["overview", "monthly", "countries", "categories", "products", "campaigns"],
        "risk": ["customer_risk", "fulfillment", "recommendations", "metrics"],
        "forecast": ["forecast", "metrics"],
        "methodology": ["metrics", "methodology"],
    }
    keys = allowed.get(view, allowed["overview"])
    return {key: data[key] for key in keys}


class handler(BaseHTTPRequestHandler):
    def _send(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "public, max-age=300" if self.command == "GET" else "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
            view = next((part.split("=", 1)[1] for part in query.split("&") if part.startswith("view=")), "overview")
            self._send(response_payload(view, load_data()))
        except Exception as exc:
            self._send({"error": "Unable to load decision intelligence", "detail": str(exc)}, 500)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 10_000:
                self._send({"error": "A question is required"}, 400)
                return
            payload = json.loads(self.rfile.read(length))
            question = str(payload.get("question", "")).strip()
            if not question or len(question) > 300:
                self._send({"error": "Question must be between 1 and 300 characters"}, 400)
                return
            self._send(answer_question(question))
        except json.JSONDecodeError:
            self._send({"error": "Invalid JSON body"}, 400)
        except Exception as exc:
            self._send({"error": "Unable to answer question", "detail": str(exc)}, 500)


if __name__ == "__main__":
    print(json.dumps(answer_question("What are the biggest business risks?"), indent=2))

