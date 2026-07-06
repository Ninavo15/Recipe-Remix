import json
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("SPOONACULAR_API_KEY", "")
if not API_KEY:
    raise ValueError(
        "SPOONACULAR_API_KEY not found in environment. Add it to your .env file."
    )

BASE_URL = "https://api.spoonacular.com"
CACHE_FILE = "spoonacular_cache.json"
OUTPUT_FILE = "recipes_cleaned.csv"

CUISINES = [
    "American",
    "Brazilian",
    "Chinese",
    "Ethiopian",
    "French",
    "Greek",
    "Indian",
    "Italian",
    "Japanese",
    "Korean",
    "Mediterranean",
    "Mexican",
    "Middle Eastern",
    "Moroccan",
    "Spanish",
    "Thai",
    "Vietnamese",
]

RECIPES_PER_CUISINE = 8


# ── Cache helpers ────────────────────────────────────────────────────────────


def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f)


# API calls with caching and error handling


def search_recipes_by_cuisine(cuisine: str, number: int = 30) -> list[dict]:
    """Return a list of {id, title} dicts for a given cuisine."""
    resp = requests.get(
        f"{BASE_URL}/recipes/complexSearch",
        params={
            "apiKey": API_KEY,
            "cuisine": cuisine,
            "number": number,
            "addRecipeInformation": False,
        },
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json().get("results", [])


def get_recipe_detail(recipe_id: int) -> dict:
    """Return full recipe info including ingredients and instructions."""
    resp = requests.get(
        f"{BASE_URL}/recipes/{recipe_id}/information",
        params={
            "apiKey": API_KEY,
            "includeNutrition": False,
        },
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


# Parsing and normalization


def parse_diet(detail: dict) -> str:
    if detail.get("vegan"):
        return "Vegan"
    if detail.get("vegetarian"):
        return "Vegetarian"
    return "None"


def parse_ingredients(detail: dict) -> str:
    items = detail.get("extendedIngredients", [])
    return " | ".join(i.get("name", "") for i in items if i.get("name"))


def parse_ingredients_quantity(detail: dict) -> str:
    items = detail.get("extendedIngredients", [])
    return " | ".join(i.get("original", "") for i in items if i.get("original"))


def parse_instructions(detail: dict) -> str:
    # Try analyzed instructions first (cleaner)
    analyzed = detail.get("analyzedInstructions", [])
    if analyzed:
        steps = []
        for section in analyzed:
            for step in section.get("steps", []):
                steps.append(step.get("step", "").strip())
        if steps:
            return " ".join(steps)

    # Fall back to raw HTML-stripped instructions
    raw = detail.get("instructions") or ""
    import re

    return re.sub(r"<[^>]+>", " ", raw).strip()


TITLE_CUISINE_OVERRIDE = {
    "korean": "Korean",
    "japanese": "Japanese",
    "chinese": "Chinese",
    "thai": "Thai",
    "vietnamese": "Vietnamese",
    "indian": "Indian",
    "italian": "Italian",
    "french": "French",
    "spanish": "Spanish",
    "greek": "Greek",
    "mexican": "Mexican",
    "middle eastern": "Middle Eastern",
    "moroccan": "Moroccan",
    "ethiopian": "Ethiopian",
    "mediterranean": "Mediterranean",
    "american": "American",
    "brazilian": "Brazilian",
}


def detail_to_row(detail: dict, cuisine: str) -> dict:
    # 1. Check if the recipe title explicitly names a cuisine — most reliable signal
    title_lower = detail.get("title", "").lower()
    resolved_cuisine = None
    for keyword, label in TITLE_CUISINE_OVERRIDE.items():
        if keyword in title_lower:
            resolved_cuisine = label
            break

    # 2. Fall back to Spoonacular's own tag, then search cuisine
    if not resolved_cuisine:
        api_cuisines = detail.get("cuisines", [])
        resolved_cuisine = api_cuisines[0] if api_cuisines else cuisine

    return {
        "title": detail.get("title", ""),
        "description": detail.get("summary", "")[:300] if detail.get("summary") else "",
        "cuisine": resolved_cuisine,
        "diet": parse_diet(detail),
        "ingredients": parse_ingredients(detail),
        "ingredients_quantity": parse_ingredients_quantity(detail),
        "instructions": parse_instructions(detail),
        "image_name": detail.get("image", ""),
        "image_path": "",
        "time_minutes": detail.get("readyInMinutes", 0),
    }


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    cache = load_cache()
    rows = []
    total_api_calls = 0

    for cuisine in CUISINES:
        print(f"\n── {cuisine} ──")

        # Search for recipe IDs
        search_key = f"search_{cuisine}"
        if search_key in cache:
            results = cache[search_key]
            print(f"  [cache] {len(results)} recipe IDs")
        else:
            try:
                results = search_recipes_by_cuisine(cuisine, RECIPES_PER_CUISINE)
                cache[search_key] = results
                save_cache(cache)
                total_api_calls += 1
                time.sleep(0.5)
                print(f"  [api]   {len(results)} recipe IDs")
            except Exception as e:
                print(f"  ERROR searching {cuisine}: {e}")
                continue

        # Fetch detail for each recipe
        for item in results:
            rid = item["id"]
            detail_key = f"detail_{rid}"

            if detail_key in cache:
                detail = cache[detail_key]
            else:
                try:
                    detail = get_recipe_detail(rid)
                    cache[detail_key] = detail
                    save_cache(cache)
                    total_api_calls += 1
                    time.sleep(0.3)
                    print(f"    fetched: {item['title']}")
                except Exception as e:
                    print(f"    ERROR fetching {rid}: {e}")
                    continue

            row = detail_to_row(detail, cuisine)
            if row["title"] and row["ingredients"] and row["instructions"]:
                rows.append(row)

    print(f"\nTotal API calls made this run: {total_api_calls}")
    print(f"Total recipes collected: {len(rows)}")

    if not rows:
        print("No recipes collected — check your API key and quota.")
        return

    df = pd.DataFrame(rows).drop_duplicates(subset=["title"]).reset_index(drop=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(df)} recipes to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
