"""100 synthetic invoices with ground-truth fields. Every name and number is made up."""
import json
import random
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).parent / "data" / "invoices.json"
FIRST = ["Northwind", "Bluebird", "Copperleaf", "Harbor", "Juniper", "Maple", "Orion", "Pinecrest",
         "Redwood", "Silverline", "Summit", "Tidewater", "Vertex", "Willow", "Zephyr", "Granite"]
SECOND = ["Supplies", "Logistics", "Analytics", "Print Works", "Foods", "Consulting", "Hardware",
          "Labs", "Textiles", "Design Co", "Freight", "Energy"]
SUFFIX = ["Ltd", "LLC", "Inc", "GmbH", "Pvt Ltd", ""]
CURRENCIES = {"USD": ["$", "USD "], "EUR": ["€", "EUR "], "GBP": ["£", "GBP "], "INR": ["₹", "INR ", "Rs. "]}
DATE_FORMATS = ["%d %B %Y", "%B %d, %Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%b-%Y", "%b %d %Y"]


def money(x):
    return f"{x:,.2f}"


def make(rng, i):
    vendor = " ".join(w for w in [rng.choice(FIRST), rng.choice(SECOND), rng.choice(SUFFIX)] if w)
    d = date(2023, 1, 1) + timedelta(days=rng.randrange(700))
    cur = rng.choice(list(CURRENCIES))
    sym = rng.choice(CURRENCIES[cur])
    items = [(rng.choice(["Consulting hours", "Shipping", "Paper reams", "License fee", "Repairs",
                          "Cloud storage", "Catering", "Office chairs", "Toner"]),
              rng.randint(1, 20), round(rng.uniform(5, 900), 2)) for _ in range(rng.randint(1, 4))]
    subtotal = round(sum(q * p for _, q, p in items), 2)
    tax = round(subtotal * rng.choice([0, 0.05, 0.1, 0.18, 0.2]), 2)
    total = round(subtotal + tax, 2)
    lines = [vendor.upper(), f"{rng.randint(1, 999)} {rng.choice(['Market St', 'High Road', 'Ring Road', 'Elm Ave'])}",
             "", f"INVOICE #{rng.randint(10000, 99999)}",
             f"Invoice date: {d.strftime(rng.choice(DATE_FORMATS))}",
             f"Due: {(d + timedelta(days=30)).strftime('%d %b %Y')}", "", "Item | Qty | Unit price"]
    lines += [f"{n} | {q} | {sym}{money(p)}" for n, q, p in items]
    lines += ["", f"Subtotal: {sym}{money(subtotal)}", f"Tax: {sym}{money(tax)}",
              f"{rng.choice(['TOTAL DUE', 'Total', 'Amount payable'])}: {sym}{money(total)}"]
    return dict(id=i, text="\n".join(lines),
                truth=dict(vendor=vendor, date=d.isoformat(), total=total, currency=cur))


if __name__ == "__main__":
    rng = random.Random(0)
    inv = [make(rng, i) for i in range(100)]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(inv, indent=1, ensure_ascii=False))
    print(inv[0]["text"], "\n", inv[0]["truth"])
