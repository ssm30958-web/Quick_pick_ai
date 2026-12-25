"""
Market price database for all 40 QuickPick AI produce classes.
Prices are per kg in Indian Rupees (₹), Grade A baseline.
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MARKET_PRICES = {
    # ── Fruits (15) ──────────────────────────────────────────
    "apple":           120,
    "banana":           50,
    "cherry":          250,
    "coconut":          40,
    "grape":            90,
    "kiwi":            180,
    "lemon":            80,
    "melon":            45,
    "orange":           80,
    "papaya":           50,
    "peach":           160,
    "pear":            140,
    "pineapple":        70,
    "strawberry":      200,
    "watermelon":       35,

    # ── Vegetables & Greens (17) ─────────────────────────────
    "beans":            65,
    "beetroot":         45,
    "cabbage":          35,
    "capsicum":         60,
    "carrot":           50,
    "cauliflower":      45,
    "chilli":           70,
    "cucumber":         40,
    "eggplant":         40,
    "garlic":          160,
    "ginger":          120,
    "maize":            35,
    "okra":             50,
    "onion":            35,
    "peas":             80,
    "potato":           30,
    "radish":           35,
    "spinach":          40,
    "sweet_potato":     45,
    "tomato":           40,
    "pumpkin":          30,

    # ── Gourds & Herbs (4) ───────────────────────────────────
    "ash_gourd":        25,
    "bitter_gourd":     55,
    "bottle_gourd":     30,
    "coriander":        80,
}

GRADE_MULTIPLIERS = {
    "A": 1.0,   # Premium  — full market price
    "B": 0.80,  # Standard — 20% discount
    "C": 0.50,  # Low grade — 50% discount
}


def normalize_name(name: str) -> str:
    """Normalise a produce class name to the price-table key."""
    if not name:
        return ""
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def get_market_price(product: str, grade: str = "A") -> float:
    """
    Return the market price (₹/kg) for a product at the given grade.
    Falls back to ₹50 for unknown produce.
    """
    key = normalize_name(product)
    base_price = MARKET_PRICES.get(key, 50)
    multiplier = GRADE_MULTIPLIERS.get(str(grade).strip().upper(), 1.0)
    return round(base_price * multiplier, 1)


def calculate_profit(market_price: float, base_cost: float) -> float:
    """Return profit = selling price − base procurement cost."""
    return round(market_price - base_cost, 1)
