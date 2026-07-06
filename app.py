import ast
import base64
import json
import os
import re
from collections import Counter
from io import BytesIO
from typing import Dict, List, Set, Tuple

from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI
from PIL import Image
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# App config
# -----------------------------
st.set_page_config(page_title="RecipeRemix", layout="wide")


# -----------------------------
# OpenAI
# -----------------------------
@st.cache_resource
def get_openai_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        try:
            api_key = st.secrets.get("OPENAI_API_KEY", "")
        except Exception:
            pass

    if not api_key:
        st.error(
            "No OPENAI_API_KEY found. "
            "Set it as an environment variable or in `.streamlit/secrets.toml`."
        )
        st.stop()

    return OpenAI(api_key=api_key)


# -----------------------------
# Ingredient normalization
# -----------------------------
NORMALIZATION_MAP = {
    "tomatoes": "tomato",
    "canned tomato": "tomato",
    "canned tomatoes": "tomato",
    "tomato puree": "tomato",
    "red onion": "onion",
    "yellow onion": "onion",
    "white onion": "onion",
    "green onions": "green onion",
    "spring onion": "green onion",
    "spring onions": "green onion",
    "scallions": "green onion",
    "olive oil": "oil",
    "vegetable oil": "oil",
    "sunflower oil": "oil",
    "canola oil": "oil",
    "garlic clove": "garlic",
    "garlic cloves": "garlic",
    "chicken breast": "chicken",
    "chicken breasts": "chicken",
    "chicken thigh": "chicken",
    "chicken thighs": "chicken",
    "bell peppers": "bell pepper",
    "capsicum": "bell pepper",
    "chilies": "chili",
    "chillies": "chili",
    "spaghetti": "pasta",
    "penne": "pasta",
    "fettuccine": "pasta",
    "ramen": "noodles",
    "udon": "noodles",
    "rice noodles": "noodles",
    "coriander": "cilantro",
    "chick peas": "chickpea",
    "garbanzo beans": "chickpea",
    "potatoes": "potato",
    "mushrooms": "mushroom",
    "beans": "bean",
}
# -----------------------------
# Words to remove from ingredient phrases for better matching and normalization
# -----------------------------
STOP_INGREDIENT_WORDS = {
    "fresh",
    "chopped",
    "sliced",
    "diced",
    "minced",
    "crushed",
    "grated",
    "to",
    "taste",
    "for",
    "and",
    "or",
    "some",
    "few",
    "optional",
    "required",
    "cup",
    "cups",
    "tbsp",
    "tsp",
    "tablespoon",
    "tablespoons",
    "teaspoon",
    "teaspoons",
    "small",
    "medium",
    "large",
    "finely",
    "roughly",
    "thinly",
    "boneless",
    "skinless",
    "extra",
    "virgin",
    "halved",
    "ground",
}
# -----------------------------
# Allergy keyword mapping for hard filtering
# -----------------------------
ALLERGY_MAP = {
    "nuts": [
        "nut",
        "nuts",
        "peanut",
        "almond",
        "cashew",
        "walnut",
        "pecan",
        "pistachio",
        "hazelnut",
    ],
    "dairy": ["milk", "cheese", "butter", "cream", "yogurt", "ghee", "paneer"],
    "gluten": ["flour", "bread", "pasta", "wheat", "maida", "soy sauce", "noodles"],
    "shellfish": ["shrimp", "prawn", "crab", "lobster", "shellfish"],
    "egg": ["egg", "eggs", "mayonnaise"],
}
# -----------------------------
# Dietary pattern keywords
# -----------------------------
MEAT_WORDS = [
    "chicken",
    "beef",
    "pork",
    "fish",
    "shrimp",
    "prawn",
    "lamb",
    "turkey",
    "mutton",
    "bacon",
]
DAIRY_WORDS = ["milk", "cheese", "butter", "cream", "yogurt", "ghee", "paneer"]
EGG_WORDS = ["egg", "eggs", "mayonnaise"]

# -----------------------------
# Cuisine keywords and pantry items for blueprint generation
# -----------------------------
CUISINE_KEYWORDS = {
    "Chinese": [
        "soy sauce",
        "ginger",
        "garlic",
        "sesame oil",
        "scallion",
        "hoisin",
        "oyster sauce",
        "five spice",
        "bok choy",
        "rice wine",
        "tofu",
        "wonton",
        "dumpling",
        "chili oil",
        "star anise",
    ],
    "Japanese": [
        "miso",
        "dashi",
        "mirin",
        "sake",
        "nori",
        "tofu",
        "sesame",
        "soy sauce",
        "rice vinegar",
        "panko",
        "wasabi",
        "edamame",
        "ramen",
        "udon",
        "tempura",
        "teriyaki",
    ],
    "Korean": [
        "gochujang",
        "doenjang",
        "kimchi",
        "sesame oil",
        "sesame seed",
        "soy sauce",
        "garlic",
        "green onion",
        "rice cake",
        "bulgogi",
        "gochugaru",
        "perilla",
        "rice wine",
        "bean paste",
    ],
    "Thai": [
        "coconut milk",
        "fish sauce",
        "lime",
        "lemongrass",
        "galangal",
        "kaffir lime",
        "thai basil",
        "palm sugar",
        "chili",
        "shrimp paste",
        "tamarind",
        "jasmine rice",
        "peanut",
        "curry paste",
    ],
    "Vietnamese": [
        "fish sauce",
        "rice noodle",
        "bean sprout",
        "mint",
        "cilantro",
        "lime",
        "lemongrass",
        "hoisin",
        "sriracha",
        "pho",
        "banh mi",
        "rice paper",
        "star anise",
        "nuoc cham",
    ],
    "Indian": [
        "cumin",
        "turmeric",
        "garam masala",
        "coriander",
        "cardamom",
        "mustard seed",
        "fenugreek",
        "curry leaf",
        "ghee",
        "paneer",
        "chickpea",
        "lentil",
        "basmati",
        "chili powder",
        "ginger",
        "dal",
        "naan",
        "tandoor",
        "masala",
    ],
    "Middle Eastern": [
        "tahini",
        "za'atar",
        "sumac",
        "pomegranate",
        "harissa",
        "cumin",
        "chickpea",
        "hummus",
        "pita",
        "falafel",
        "lamb",
        "freekeh",
        "rose water",
        "saffron",
        "flatbread",
        "bulgur",
        "lemon",
    ],
    "Italian": [
        "basil",
        "oregano",
        "parmesan",
        "pasta",
        "tomato",
        "olive oil",
        "mozzarella",
        "ricotta",
        "prosciutto",
        "pancetta",
        "balsamic",
        "risotto",
        "polenta",
        "cannellini",
        "pecorino",
        "capers",
    ],
    "French": [
        "butter",
        "cream",
        "shallot",
        "thyme",
        "dijon",
        "wine",
        "tarragon",
        "gruyere",
        "brie",
        "herbes de provence",
        "leek",
        "baguette",
        "bechamel",
        "roux",
        "lardons",
        "calvados",
    ],
    "Spanish": [
        "paprika",
        "saffron",
        "chorizo",
        "olive oil",
        "tomato",
        "garlic",
        "sherry",
        "manchego",
        "piquillo",
        "serrano",
        "paella",
        "rice",
        "almonds",
        "lemon",
        "pimento",
    ],
    "Greek": [
        "feta",
        "olive oil",
        "lemon",
        "oregano",
        "kalamata",
        "tzatziki",
        "yogurt",
        "lamb",
        "pita",
        "eggplant",
        "tomato",
        "dill",
        "cucumber",
        "phyllo",
        "honey",
    ],
    "Mediterranean": [
        "olive oil",
        "lemon",
        "chickpea",
        "parsley",
        "feta",
        "eggplant",
        "zucchini",
        "tomato",
        "garlic",
        "oregano",
        "capers",
        "anchovy",
    ],
    "Mexican": [
        "lime",
        "black bean",
        "corn",
        "chili",
        "cilantro",
        "avocado",
        "cumin",
        "cotija",
        "jalapeño",
        "chipotle",
        "tomatillo",
        "epazote",
        "queso",
        "tortilla",
        "salsa",
        "achiote",
    ],
    "American": [
        "barbecue",
        "cheddar",
        "bacon",
        "ranch",
        "maple syrup",
        "cornmeal",
        "biscuit",
        "pulled pork",
        "coleslaw",
        "hot sauce",
        "butter",
        "burger",
        "mac and cheese",
        "sweet potato",
        "pecan",
    ],
    "Brazilian": [
        "black bean",
        "farofa",
        "coconut milk",
        "lime",
        "cilantro",
        "churrasco",
        "pão de queijo",
        "hearts of palm",
        "malagueta",
        "cassava",
        "guaraná",
        "dende oil",
    ],
    "Moroccan": [
        "ras el hanout",
        "harissa",
        "preserved lemon",
        "saffron",
        "cumin",
        "cinnamon",
        "coriander",
        "chickpea",
        "couscous",
        "lamb",
        "apricot",
        "almond",
        "honey",
        "tagine",
        "ginger",
    ],
    "Ethiopian": [
        "berbere",
        "niter kibbeh",
        "injera",
        "teff",
        "lentil",
        "fenugreek",
        "turmeric",
        "cumin",
        "cardamom",
        "ginger",
        "clarified butter",
    ],
}

# -----------------------------
# Pantry items commonly associated with each cuisine for blueprint ingredient suggestions
# -----------------------------
CUISINE_PANTRY = {
    "Chinese": ["soy sauce", "ginger", "sesame oil"],
    "Japanese": ["soy sauce", "miso", "rice vinegar"],
    "Korean": ["gochujang", "sesame oil", "garlic"],
    "Thai": ["coconut milk", "fish sauce", "lime"],
    "Vietnamese": ["fish sauce", "lime", "cilantro"],
    "Indian": ["cumin", "turmeric", "garam masala"],
    "Middle Eastern": ["tahini", "cumin", "lemon"],
    "Italian": ["basil", "oregano", "olive oil"],
    "French": ["butter", "thyme", "dijon"],
    "Spanish": ["paprika", "olive oil", "garlic"],
    "Greek": ["lemon", "olive oil", "oregano"],
    "Mediterranean": ["lemon", "olive oil", "parsley"],
    "Mexican": ["cumin", "lime", "cilantro"],
    "American": ["barbecue", "cheddar", "butter"],
    "Brazilian": ["lime", "cilantro", "black bean"],
    "Moroccan": ["cumin", "cinnamon", "preserved lemon"],
    "Ethiopian": ["berbere", "lentil", "niter kibbeh"],
}
# -----------------------------
# Dish type rules for blueprint generation based on ingredients and cuisines (how to cook the dish)
# -----------------------------
DISH_TYPE_RULES = {
    "pasta": {"keywords": ["pasta"], "methods": ["boil", "saute", "combine"]},
    "noodle bowl": {"keywords": ["noodles"], "methods": ["boil", "saute", "toss"]},
    "rice bowl": {"keywords": ["rice"], "methods": ["cook", "saute", "assemble"]},
    "curry skillet": {
        "keywords": ["coconut milk", "chickpea", "potato"],
        "methods": ["saute", "simmer", "finish"],
    },
    "stir-fry": {
        "keywords": ["bell pepper", "soy sauce", "tofu", "mushroom"],
        "methods": ["prep", "saute", "toss"],
    },
    "soup": {"keywords": ["broth", "stock"], "methods": ["saute", "simmer", "serve"]},
    "salad": {
        "keywords": ["lettuce", "cucumber", "spinach"],
        "methods": ["prep", "mix", "dress"],
    },
}
DEFAULT_METHODS = ["prep", "saute", "simmer", "serve"]


# -----------------------------
# Text helpers
# -----------------------------
def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return NORMALIZATION_MAP.get(text, text)


def normalize_ingredient_phrase(text: str) -> str:
    text = normalize_text(text)
    words = [w for w in text.split() if w not in STOP_INGREDIENT_WORDS]
    cleaned = " ".join(words).strip()
    return NORMALIZATION_MAP.get(cleaned, cleaned)


def split_ingredient_text(text: str) -> List[str]:
    if pd.isna(text):
        return []

    raw = str(text).strip()
    if not raw:
        return []

    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            parts = [str(x) for x in parsed]
        else:
            parts = re.split(r",|;|\||\[|\]", raw)
    except Exception:
        parts = re.split(r",|;|\||\[|\]", raw)

    cleaned = []
    for part in parts:
        item = normalize_ingredient_phrase(part.replace("'", "").replace('"', ""))
        if item:
            cleaned.append(item)

    return cleaned


def parse_user_ingredients(user_text: str) -> List[str]:
    return [x for x in split_ingredient_text(user_text) if x]


def contains_allergy(ingredients_text: str, allergy: str) -> bool:
    if not allergy or allergy == "None":
        return False

    haystack = normalize_text(ingredients_text)
    keywords = ALLERGY_MAP.get(allergy.lower(), [allergy.lower()])
    return any(keyword in haystack for keyword in keywords)


def matches_diet(ingredients_text: str, diet: str) -> bool:
    if not diet or diet == "None":
        return True

    haystack = normalize_text(ingredients_text)

    if diet == "Vegetarian":
        return not any(word in haystack for word in MEAT_WORDS)

    if diet == "Vegan":
        return (
            not any(word in haystack for word in MEAT_WORDS)
            and not any(word in haystack for word in DAIRY_WORDS)
            and not any(word in haystack for word in EGG_WORDS)
        )

    return True


def infer_recipe_time(instructions_text: str) -> int:
    text = str(instructions_text).lower()
    quick_words = ["stir", "mix", "toss", "salad"]
    medium_words = ["saute", "simmer", "boil", "pan", "cook until"]
    long_words = ["bake", "roast", "marinate", "slow cook", "braise"]

    if any(word in text for word in long_words):
        return 50
    if any(word in text for word in medium_words):
        return 30
    if any(word in text for word in quick_words):
        return 15
    return 25


def show_recipe_image(image_name: str, width: int = 300):
    """Display a recipe image from a Spoonacular URL."""
    url = str(image_name).strip()
    if not url.startswith("http"):
        return
    st.image(url, width=width)


def ordered_unique(items: List[str]) -> List[str]:
    seen = set()
    output = []
    for item in items:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            output.append(item)
    return output


# -----------------------------
# Data loading
# -----------------------------
@st.cache_data
def load_data(csv_path: str = "recipes_cleaned.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path).fillna("")

    required_columns = [
        "title",
        "description",
        "cuisine",
        "diet",
        "ingredients",
        "ingredients_quantity",
        "instructions",
        "image_name",
        "image_path",
        "time_minutes",
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    for col in [
        "title",
        "ingredients",
        "instructions",
        "description",
        "cuisine",
        "diet",
        "image_name",
        "image_path",
    ]:
        df[col] = df[col].astype(str).str.strip()

    df["ingredient_list"] = df["ingredients"].apply(split_ingredient_text)
    df["ingredient_set"] = df["ingredient_list"].apply(set)

    df["time_minutes"] = pd.to_numeric(df["time_minutes"], errors="coerce").fillna(0)
    df["estimated_dataset_time"] = df["time_minutes"]
    df.loc[df["estimated_dataset_time"] <= 0, "estimated_dataset_time"] = df[
        "instructions"
    ].apply(infer_recipe_time)

    inferred_cuisines = []
    for _, row in df.iterrows():
        cuisine_value = str(row["cuisine"]).strip()
        if cuisine_value and cuisine_value.lower() != "unknown":
            inferred_cuisines.append(cuisine_value)
        else:
            inferred_cuisines.append(
                infer_cuisine_from_text(
                    f"{row['title']} {row['ingredients']} {row['instructions']}"
                )
            )

    df["cuisine_inferred"] = inferred_cuisines

    df["search_text"] = (
        df["title"]
        + " "
        + df["ingredients"]
        + " "
        + df["instructions"]
        + " "
        + df["description"]
        + " "
        + df["cuisine_inferred"]
        + " "
        + df["diet"]
    ).str.lower()

    return df


@st.cache_resource
def build_index(csv_path: str = "recipes_cleaned.csv"):
    df = load_data(csv_path)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    tfidf_matrix = vectorizer.fit_transform(df["search_text"])
    return vectorizer, tfidf_matrix


# -----------------------------
# Cuisine / pattern helpers
# -----------------------------
def infer_cuisine_from_text(text: str) -> str:
    haystack = normalize_text(text)
    scores = {}

    # Distinctive single-cuisine markers get a high weight bonus
    UNIQUE_MARKERS = {
        "miso": "Japanese",
        "nori": "Japanese",
        "dashi": "Japanese",
        "mirin": "Japanese",
        "sake": "Japanese",
        "panko": "Japanese",
        "wasabi": "Japanese",
        "edamame": "Japanese",
        "tempura": "Japanese",
        "gochujang": "Korean",
        "kimchi": "Korean",
        "doenjang": "Korean",
        "gochugaru": "Korean",
        "bulgogi": "Korean",
        "lemongrass": "Thai",
        "galangal": "Thai",
        "kaffir lime": "Thai",
        "thai basil": "Thai",
        "fish sauce": "Thai",
        "shrimp paste": "Thai",
        "pho": "Vietnamese",
        "banh mi": "Vietnamese",
        "nuoc cham": "Vietnamese",
        "rice paper": "Vietnamese",
        "bean sprout": "Vietnamese",
        "garam masala": "Indian",
        "turmeric": "Indian",
        "ghee": "Indian",
        "paneer": "Indian",
        "cardamom": "Indian",
        "fenugreek": "Indian",
        "dal": "Indian",
        "naan": "Indian",
        "tandoor": "Indian",
        "tahini": "Middle Eastern",
        "za atar": "Middle Eastern",
        "sumac": "Middle Eastern",
        "harissa": "Middle Eastern",
        "hummus": "Middle Eastern",
        "falafel": "Middle Eastern",
        "ras el hanout": "Moroccan",
        "preserved lemon": "Moroccan",
        "tagine": "Moroccan",
        "couscous": "Moroccan",
        "berbere": "Ethiopian",
        "injera": "Ethiopian",
        "teff": "Ethiopian",
        "parmesan": "Italian",
        "mozzarella": "Italian",
        "ricotta": "Italian",
        "prosciutto": "Italian",
        "pancetta": "Italian",
        "balsamic": "Italian",
        "risotto": "Italian",
        "polenta": "Italian",
        "dijon": "French",
        "tarragon": "French",
        "gruyere": "French",
        "bechamel": "French",
        "herbes de provence": "French",
        "chorizo": "Spanish",
        "saffron": "Spanish",
        "paella": "Spanish",
        "manchego": "Spanish",
        "sherry": "Spanish",
        "feta": "Greek",
        "tzatziki": "Greek",
        "kalamata": "Greek",
        "phyllo": "Greek",
        "chipotle": "Mexican",
        "tomatillo": "Mexican",
        "epazote": "Mexican",
        "achiote": "Mexican",
        "cotija": "Mexican",
        "tortilla": "Mexican",
        "maple syrup": "American",
        "barbecue": "American",
        "cornmeal": "American",
        "farofa": "Brazilian",
        "pao de queijo": "Brazilian",
        "churrasco": "Brazilian",
        "hoisin": "Chinese",
        "five spice": "Chinese",
        "bok choy": "Chinese",
        "wonton": "Chinese",
        "dumpling": "Chinese",
    }

    # Apply unique marker bonuses first
    for marker, cuisine in UNIQUE_MARKERS.items():
        if marker in haystack:
            scores[cuisine] = scores.get(cuisine, 0) + 3

    # Then add regular keyword scores
    for cuisine, keywords in CUISINE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in haystack)
        if score > 0:
            scores[cuisine] = scores.get(cuisine, 0) + score

    if not scores:
        return "Fusion"

    return max(scores, key=scores.get)


def choose_dish_type(ingredients: List[str], cuisines: List[str]) -> str:
    lowered = " ".join(i.lower() for i in ingredients)

    for dish_type, rule in DISH_TYPE_RULES.items():
        if any(keyword in lowered for keyword in rule["keywords"]):
            return dish_type

    if (
        "Thai" in cuisines
        or "Indian" in cuisines
        or "Moroccan" in cuisines
        or "Ethiopian" in cuisines
    ):
        return "curry skillet"
    if "Italian" in cuisines or "French" in cuisines:
        return "pasta"
    if (
        "Japanese" in cuisines
        or "Chinese" in cuisines
        or "Korean" in cuisines
        or "Vietnamese" in cuisines
    ):
        return "stir-fry"
    if "Mexican" in cuisines or "Brazilian" in cuisines:
        return "rice bowl"
    if (
        "Greek" in cuisines
        or "Mediterranean" in cuisines
        or "Spanish" in cuisines
        or "Middle Eastern" in cuisines
    ):
        return "skillet remix"

    return "skillet remix"


def collect_methods_from_recipes(retrieved_df: pd.DataFrame) -> List[str]:
    methods = []

    for _, row in retrieved_df.iterrows():
        text = normalize_text(row.get("instructions", ""))

        if any(k in text for k in ["boil", "boiled"]):
            methods.append("boil")
        if any(k in text for k in ["saute", "sauté", "fried", "stir fry", "stir-fry"]):
            methods.append("saute")
        if any(k in text for k in ["simmer", "reduce"]):
            methods.append("simmer")
        if any(k in text for k in ["bake", "roast"]):
            methods.append("bake")
        if any(k in text for k in ["mix", "toss"]):
            methods.append("toss")

    methods = ordered_unique(methods)
    return methods or DEFAULT_METHODS


def choose_extra_ingredients(
    retrieved_df: pd.DataFrame,
    user_ingredients: List[str],
    allergy: str,
    cuisines: List[str],
    limit: int = 5,
) -> List[str]:
    extras = []
    existing = {x.lower() for x in user_ingredients}

    for cuisine in cuisines:
        for item in CUISINE_PANTRY.get(cuisine, []):
            if item.lower() not in existing and not contains_allergy(item, allergy):
                extras.append(item)
                existing.add(item.lower())
            if len(extras) >= limit:
                return extras

    for _, row in retrieved_df.iterrows():
        for ing in row["ingredient_list"]:
            key = ing.lower()
            if key and key not in existing and len(key) > 1:
                if allergy != "None" and contains_allergy(key, allergy):
                    continue
                extras.append(ing)
                existing.add(key)

            if len(extras) >= limit:
                return ordered_unique(extras)

    return ordered_unique(extras)


def build_flavor_profile(cuisines: List[str], ingredients: List[str]) -> List[str]:
    profile = []
    joined = " ".join(ingredients).lower()

    if any(x in joined for x in ["chili", "gochujang", "pepper"]):
        profile.append("spicy")
    if any(x in joined for x in ["lime", "lemon", "vinegar"]):
        profile.append("bright")
    if any(x in joined for x in ["coconut milk", "cream", "butter"]):
        profile.append("creamy")
    if any(x in joined for x in ["soy sauce", "miso", "parmesan", "cheese"]):
        profile.append("savory")

    if not profile:
        if "Thai" in cuisines or "Mexican" in cuisines:
            profile.extend(["bright", "savory"])
        elif "Italian" in cuisines:
            profile.extend(["savory", "herby"])
        else:
            profile.extend(["savory", "balanced"])

    return ordered_unique(profile)


def title_case_join(cuisines: List[str]) -> str:
    if len(cuisines) >= 2:
        return f"{cuisines[0]} x {cuisines[1]}"
    if cuisines:
        return cuisines[0]
    return "Fusion"


def extract_pattern_summary(retrieved_df: pd.DataFrame) -> Dict:
    ingredient_counter: Counter = Counter()
    cuisines = []

    for _, row in retrieved_df.iterrows():
        ingredient_counter.update(row["ingredient_list"])
        cuisine_value = str(row.get("cuisine_inferred", "")).strip()
        if cuisine_value:
            cuisines.append(cuisine_value)

    common_ingredients = [item for item, _ in ingredient_counter.most_common(8)]
    common_cuisines = [item for item, _ in Counter(cuisines).most_common(3)]
    methods = collect_methods_from_recipes(retrieved_df)

    return {
        "common_ingredients": common_ingredients,
        "common_cuisines": common_cuisines,
        "methods": methods,
    }


# -----------------------------
# Retrieval
# -----------------------------
def score_recipe_row(
    row,
    user_ingredients: Set[str],
    diet: str,
    allergy: str,
    max_time: int,
    cuisines: List[str],
) -> Tuple[int, float]:
    overlap = len(user_ingredients.intersection(row["ingredient_set"]))
    missing_user_items = len(user_ingredients.difference(row["ingredient_set"]))
    rule_score = 0.0

    if allergy != "None" and contains_allergy(str(row["ingredients"]), allergy):
        rule_score -= 100.0

    if diet != "None" and not matches_diet(str(row["ingredients"]), diet):
        rule_score -= 50.0

    recipe_time = float(row["estimated_dataset_time"])
    if max_time and recipe_time > float(max_time):
        rule_score -= 5.0

    recipe_cuisine = str(row.get("cuisine_inferred", "")).strip().lower()
    if cuisines and recipe_cuisine:
        if any(c.lower() in recipe_cuisine for c in cuisines):
            rule_score += 2.0

    rule_score += overlap * 0.9
    rule_score -= missing_user_items * 0.1

    return overlap, rule_score


def retrieve_recipes(
    df: pd.DataFrame,
    user_ingredients: List[str],
    diet: str,
    allergy: str,
    max_time: int,
    cuisines: List[str],
    top_k: int = 5,
) -> pd.DataFrame:
    vectorizer, tfidf_matrix = build_index()

    query_parts = []
    if user_ingredients:
        query_parts.append(" ".join(user_ingredients))
    if cuisines:
        query_parts.extend(cuisines)
    if diet != "None":
        query_parts.append(diet)

    query = " ".join(query_parts).strip() or "recipe"
    query_vec = vectorizer.transform([query])
    similarity_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    results = df.copy()
    results["similarity"] = similarity_scores

    user_set = set(user_ingredients)
    scored = results.apply(
        lambda row: score_recipe_row(row, user_set, diet, allergy, max_time, cuisines),
        axis=1,
    )

    results["ingredient_overlap"] = [item[0] for item in scored]
    results["rule_score"] = [item[1] for item in scored]
    results["final_score"] = results["similarity"] + results["rule_score"]

    # Hard filter: allergy
    if allergy != "None":
        results = results[
            ~results["ingredients"]
            .astype(str)
            .apply(lambda x: contains_allergy(x, allergy))
        ]

    # Hard filter: diet
    if diet != "None":
        results = results[
            results["ingredients"].astype(str).apply(lambda x: matches_diet(x, diet))
        ]

    # Hard filter: time
    if max_time:
        results = results[results["estimated_dataset_time"] <= float(max_time)]

    # Hard filter: cuisine — keep only recipes whose inferred cuisine matches
    # at least one requested cuisine; if no cuisines requested, skip this filter
    if cuisines:

        def matches_cuisine(row_cuisine: str) -> bool:
            rc = row_cuisine.lower()
            return any(c.lower() in rc or rc in c.lower() for c in cuisines)

        cuisine_mask = results["cuisine_inferred"].astype(str).apply(matches_cuisine)
        cuisine_filtered = results[cuisine_mask]
        # Fall back to full set if strict filter leaves nothing
        results = cuisine_filtered if not cuisine_filtered.empty else results

    # Hard filter: require at least 1 user ingredient overlap
    if user_ingredients:
        overlap_mask = results["ingredient_overlap"] > 0
        overlap_filtered = results[overlap_mask]
        results = overlap_filtered if not overlap_filtered.empty else results

    results = results.sort_values(
        by=[
            "ingredient_overlap",
            "final_score",
            "similarity",
            "estimated_dataset_time",
        ],
        ascending=[False, False, False, True],
    )

    return results.head(top_k).reset_index(drop=True)


# -----------------------------
# Blueprint building
# -----------------------------
def build_blueprint(
    user_ingredients: List[str],
    diet: str,
    allergy: str,
    max_time: int,
    cuisine_1: str,
    cuisine_2: str,
    retrieved_df: pd.DataFrame,
) -> Dict:
    requested_cuisines = [c for c in [cuisine_1, cuisine_2] if c and c != "None"]
    patterns = extract_pattern_summary(retrieved_df)

    if not requested_cuisines:
        requested_cuisines = patterns["common_cuisines"][:2] or ["Fusion"]

    extras = choose_extra_ingredients(
        retrieved_df=retrieved_df,
        user_ingredients=user_ingredients,
        allergy=allergy,
        cuisines=requested_cuisines,
        limit=5,
    )

    final_ingredients = ordered_unique(user_ingredients + extras)
    dish_type = choose_dish_type(final_ingredients, requested_cuisines)
    methods = collect_methods_from_recipes(retrieved_df)

    if max_time:
        estimated_time = min(
            max_time, max(15, int(retrieved_df["estimated_dataset_time"].median()))
        )
    else:
        estimated_time = max(15, int(retrieved_df["estimated_dataset_time"].median()))

    return {
        "dish_type": dish_type,
        "base_cuisines": requested_cuisines[:2],
        "core_ingredients": final_ingredients[:10],
        "borrowed_patterns": patterns["common_ingredients"][:6],
        "methods": methods[:4],
        "flavor_profile": build_flavor_profile(requested_cuisines, final_ingredients),
        "estimated_time": estimated_time,
        "diet": diet,
        "allergy": allergy,
        "inspired_by": retrieved_df["title"].head(3).tolist(),
    }


# -----------------------------
# AI recipe generation
# -----------------------------
def build_rag_context(retrieved_df: pd.DataFrame, max_recipes: int = 3) -> str:
    if retrieved_df.empty:
        return "No matching recipes found in the dataset."

    parts = []
    for i, (_, row) in enumerate(retrieved_df.head(max_recipes).iterrows(), 1):
        cuisine = str(row.get("cuisine_inferred", "")).strip() or "Unknown"
        parts.append(
            f"Recipe {i}: {row['title']} ({cuisine})\n"
            f"  Ingredients: {str(row['ingredients'])[:300]}\n"
            f"  Method: {str(row['instructions'])[:250]}..."
        )

    return "\n\n".join(parts)


def extract_json_object(text: str) -> Dict:
    text = text.strip()

    # Remove common code fence wrappers
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    # First try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass

    # Then try extracting the first JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group(0))

    raise json.JSONDecodeError("No valid JSON object found", text, 0)


def generate_recipe_remix(blueprint: Dict, retrieved_df: pd.DataFrame) -> Dict:
    """
    Call the OpenAI API to generate a creative remix recipe grounded
    in the blueprint and retrieved recipe context.
    Falls back to template generation if the API call fails.
    """
    client = get_openai_client()
    rag_context = build_rag_context(retrieved_df)

    cuisine_label = title_case_join(blueprint["base_cuisines"])
    ingredients_str = ", ".join(blueprint["core_ingredients"])
    flavor_str = ", ".join(blueprint["flavor_profile"])
    methods_str = ", ".join(blueprint["methods"])
    diet = blueprint.get("diet", "None")
    allergy = blueprint.get("allergy", "None")
    max_time = blueprint.get("estimated_time", 30)
    dish_type = blueprint.get("dish_type", "dish")

    diet_rule = (
        f"The recipe MUST be {diet}." if diet != "None" else "No dietary restriction."
    )
    allergy_rule = (
        f"NEVER include {allergy} ingredients."
        if allergy != "None"
        else "No allergy restriction."
    )

    prompt = f"""You are RecipeRemix, a creative culinary AI for a computational creativity research project.
Your task is to generate a creative, grounded remix recipe based on retrieved real recipes and a structured blueprint.

=== RETRIEVED RECIPE CONTEXT (from dataset) ===
{rag_context}

=== BLUEPRINT ===
Cuisine blend: {cuisine_label}
Dish type: {dish_type}
Core ingredients: {ingredients_str}
Flavor profile: {flavor_str}
Cooking methods extracted from retrieved recipes: {methods_str}
Max time: {max_time} minutes
Diet: {diet}
Allergy: {allergy}
Inspired by: {', '.join(blueprint.get('inspired_by', []))}

=== CONSTRAINTS ===
- {diet_rule}
- {allergy_rule}
- Estimated time must be {max_time} minutes or less.
- Use ALL core ingredients listed above.
- You may add up to 4 smart extras that complement the cuisine blend.
- Ground the recipe in techniques and pairings drawn from the retrieved context above.

=== OUTPUT FORMAT ===
Respond ONLY with a valid JSON object. No markdown, no backticks, no explanation outside the JSON.

{{
  "title": "string",
  "description": "string (1 concise sentence)",
  "cuisine_mix": ["string", "string"],
  "estimated_time": number,
  "difficulty": "Easy|Medium|Hard",
  "servings": 4,
  "ingredients": ["string with quantity, e.g. '2 cloves garlic, minced'"],
  "steps": ["string (6-8 clear, beginner-friendly steps)"],
  "why_this_remix": "string (1-2 sentences on the creative grounding logic)",
  "inspired_by": ["recipe title 1", "recipe title 2"],
  "nutrition_per_serving": {{
    "calories": number,
    "protein_g": number,
    "carbs_g": number,
    "fat_g": number,
    "fiber_g": number
  }},
  "chef_tip": "string (one practical cooking insight specific to this dish)"
}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.choices[0].message.content.strip()
        result = extract_json_object(raw)

        result.setdefault("cuisine_mix", blueprint["base_cuisines"])
        result.setdefault("inspired_by", blueprint["inspired_by"])
        result.setdefault("estimated_time", blueprint["estimated_time"])
        result.setdefault("difficulty", "Medium")
        result.setdefault("servings", 4)
        result.setdefault("ingredients", blueprint["core_ingredients"])
        result.setdefault(
            "steps",
            ["Prepare the ingredients.", "Cook and combine them.", "Serve warm."],
        )
        result.setdefault("why_this_remix", "Grounded in retrieved recipe patterns.")
        result.setdefault("nutrition_per_serving", None)
        result.setdefault("chef_tip", "")

        return result

    except json.JSONDecodeError as e:
        st.warning(
            f"AI returned malformed JSON ({e}). Falling back to template generation."
        )
        return template_fallback(blueprint)
    except Exception as e:
        st.warning(f"AI generation failed ({e}). Falling back to template generation.")
        return template_fallback(blueprint)

def template_fallback(blueprint: Dict) -> Dict:
    ings = blueprint["core_ingredients"]
    base = ", ".join(ings[:4]) if ings else "the prepared ingredients"
    methods = blueprint["methods"]
    dish_type = blueprint["dish_type"].lower()

    if "pasta" in dish_type:
        steps = [
            "Prep the ingredients and bring a pot of water to a boil for the pasta.",
            "Cook the pasta until just tender, then reserve a little cooking water.",
            f"In a pan, sauté aromatics and build the sauce with {base}.",
            "Fold the pasta into the pan, loosen with reserved water if needed.",
            "Finish with final seasoning and serve hot.",
        ]
    elif "curry" in dish_type:
        steps = [
            "Prep the ingredients so everything is ready before cooking.",
            "Sauté the aromatics first, then toast the key spices until fragrant.",
            f"Add {base} and cook briefly to build depth.",
            "Pour in the liquid and simmer until the sauce thickens.",
            "Taste, adjust seasoning, and serve warm.",
        ]
    elif "stir-fry" in dish_type:
        steps = [
            "Prep all ingredients into bite-sized pieces for quick cooking.",
            "Heat a pan and sauté aromatics first, followed by firm ingredients.",
            f"Add {base} and cook over high heat, stirring often.",
            "Add sauce elements and toss until coated and glossy.",
            "Serve immediately while hot.",
        ]
    else:
        steps = [
            "Prep the ingredients by washing, chopping, and measuring everything.",
            "Heat a little oil in a pan and start with the aromatics.",
            f"Add {base} and cook until the mixture softens and comes together.",
            f"Use {', '.join(methods[:3])} to build flavor and finish the dish.",
            "Taste, adjust seasoning, and serve warm.",
        ]

    cuisine_label = title_case_join(blueprint["base_cuisines"])
    key = ings[:2]
    title = f"{cuisine_label} {key[0].title() if key else 'Fusion'} {blueprint['dish_type'].title()}"
    flavor = ", ".join(blueprint["flavor_profile"])

    return {
        "title": title,
        "description": (
            f"A {cuisine_label.lower()} remix grounded in retrieved recipe patterns, "
            f"designed as a {blueprint['dish_type']} with a {flavor} flavor profile."
        ),
        "cuisine_mix": blueprint["base_cuisines"],
        "estimated_time": blueprint["estimated_time"],
        "difficulty": "Medium",
        "servings": 4,
        "ingredients": ings,
        "steps": steps,
        "why_this_remix": "Generated from blueprint patterns as a fallback when AI output was unavailable.",
        "inspired_by": blueprint.get("inspired_by", []),
        "nutrition_per_serving": None,
        "chef_tip": "Taste and adjust seasoning at every stage.",
    }


# -----------------------------
# Validation and revision
# -----------------------------
def validate_recipe(
    recipe: Dict,
    user_ingredients: List[str],
    diet: str,
    allergy: str,
    max_time: int,
    cuisines: List[str],
) -> Dict:
    ingredients_text = " ".join(recipe.get("ingredients", [])).lower()
    steps_text = " ".join(recipe.get("steps", [])).lower()
    steps = recipe.get("steps", [])
    estimated_time = recipe.get("estimated_time", 999)

    cuisine_signals = 0
    for cuisine in cuisines:
        for kw in CUISINE_KEYWORDS.get(cuisine, []):
            if kw in ingredients_text or kw in steps_text:
                cuisine_signals += 1
                break

    report = {
        "uses_user_ingredients": (
            all(ing.lower() in ingredients_text for ing in user_ingredients)
            if user_ingredients
            else True
        ),
        "allergy_safe": not contains_allergy(ingredients_text, allergy),
        "diet_ok": matches_diet(ingredients_text, diet),
        "time_ok": estimated_time <= max_time if max_time else True,
        "has_steps": len(steps) >= 3,
        "cuisine_coherence": cuisine_signals >= max(1, min(2, len(cuisines))),
    }

    report["overall_pass"] = all(report.values())
    return report


def revise_recipe_from_report(recipe: Dict, blueprint: Dict, report: Dict) -> Dict:
    revised = dict(recipe)
    ingredients = recipe.get("ingredients", [])[:]
    cuisines = blueprint.get("base_cuisines", [])

    if not report["cuisine_coherence"]:
        for cuisine in cuisines:
            for pantry_item in CUISINE_PANTRY.get(cuisine, []):
                if pantry_item not in ingredients:
                    ingredients.append(pantry_item)
                    break

    revised["ingredients"] = ordered_unique(ingredients)[:12]
    return revised


# -----------------------------
# Image generation
# -----------------------------
def summarize_key_ingredients(ingredients: List[str], limit: int = 6) -> str:
    items = ingredients[:limit]
    if not items:
        return "seasonal ingredients"
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def choose_plating_style(dish_type: str) -> str:
    dish = str(dish_type).lower()

    if "pasta" in dish or "noodle" in dish:
        return "served in a shallow ceramic bowl with elegant twirled presentation"
    if "rice bowl" in dish:
        return "served in a modern stoneware bowl with layered toppings"
    if "curry" in dish or "soup" in dish:
        return "served in a warm handcrafted bowl with rich sauce visible"
    if "salad" in dish:
        return "arranged in a wide plate with fresh colorful ingredients"
    if "stir-fry" in dish:
        return "served on a matte plate with glossy finish and visible texture"

    return "beautifully plated on modern ceramic tableware"


def generate_image_prompt(recipe: Dict, blueprint: Dict) -> str:
    title = recipe.get("title", "fusion dish")
    cuisines = recipe.get("cuisine_mix", []) or blueprint.get("base_cuisines", [])
    cuisine_label = " and ".join(cuisines) if cuisines else "fusion"
    dish_type = blueprint.get("dish_type", "dish")
    flavor_profile = ", ".join(blueprint.get("flavor_profile", [])) or "savory"
    ingredient_summary = summarize_key_ingredients(
        recipe.get("ingredients", []), limit=6
    )
    plating_style = choose_plating_style(dish_type)

    return (
        f"A realistic professional food photograph of {title}, a {cuisine_label} fusion {dish_type}, "
        f"made with {ingredient_summary}. The dish should look {flavor_profile}, freshly cooked, and appetizing, "
        f"{plating_style}, soft natural lighting, high detail, restaurant-style presentation, top-down food photography, "
        f"clean background, no text, no watermark."
    )


def generate_recipe_image(recipe: Dict, blueprint: Dict) -> "Image.Image":
    import ssl, urllib.request

    client = get_openai_client()
    prompt = generate_image_prompt(recipe, blueprint)

    result = client.images.generate(
        model="dall-e-3",
        prompt=prompt,
        size="1024x1024",
        response_format="url",
        n=1,
    )

    image_url = result.data[0].url
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(image_url, context=ctx) as resp:
        image_bytes = resp.read()

    return Image.open(BytesIO(image_bytes)), prompt


# -----------------------------
# UI helpers
# -----------------------------
def display_recipe(
    recipe: Dict,
    show_image: bool = False,
    blueprint: Dict = None,
    image=None,
):
    st.markdown(f"### {recipe.get('title', 'Untitled Recipe')}")
    st.write(recipe.get("description", ""))

    if recipe.get("inspired_by"):
        st.caption("Inspired by: " + ", ".join(recipe["inspired_by"]))

    if recipe.get("cuisine_mix"):
        st.write("**Cuisine mix:** " + " + ".join(recipe["cuisine_mix"]))

    meta_cols = st.columns(3)
    meta_cols[0].metric("Estimated time", f"{recipe.get('estimated_time', '?')} min")
    meta_cols[1].metric("Difficulty", recipe.get("difficulty", "—"))
    meta_cols[2].metric("Servings", recipe.get("servings", 4))

    # Show recipe image alongside ingredients/steps when available
    if show_image and blueprint is not None:
        img_col, detail_col = st.columns([1, 1])
        with img_col:
            cached_img = (
                image
                if image is not None
                else st.session_state.get("generated_recipe_image")
            )
            if cached_img is not None:
                st.image(cached_img, caption="AI-generated dish", width="stretch")
            else:
                st.info("Image will appear here after generation.")
        with detail_col:
            ingr_col, step_col = st.columns(2)
            with ingr_col:
                st.markdown("**Ingredients**")
                for ing in recipe.get("ingredients", []):
                    st.write(f"- {ing}")
            with step_col:
                st.markdown("**Steps**")
                for idx, step in enumerate(recipe.get("steps", []), start=1):
                    st.write(f"{idx}. {step}")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Ingredients**")
            for ing in recipe.get("ingredients", []):
                st.write(f"- {ing}")
        with col2:
            st.markdown("**Steps**")
            for idx, step in enumerate(recipe.get("steps", []), start=1):
                st.write(f"{idx}. {step}")

    if recipe.get("why_this_remix"):
        st.info(f" **Why this remix:** {recipe['why_this_remix']}")

    if recipe.get("chef_tip"):
        st.success(f" **Tip:** {recipe['chef_tip']}")

    nutrition = recipe.get("nutrition_per_serving")
    if nutrition:
        st.markdown("**Nutrition per serving (estimated)**")
        n_cols = st.columns(5)
        n_cols[0].metric("Calories", f"{nutrition.get('calories', '?')} kcal")
        n_cols[1].metric("Protein", f"{nutrition.get('protein_g', '?')}g")
        n_cols[2].metric("Carbs", f"{nutrition.get('carbs_g', '?')}g")
        n_cols[3].metric("Fat", f"{nutrition.get('fat_g', '?')}g")
        n_cols[4].metric("Fiber", f"{nutrition.get('fiber_g', '?')}g")


# -----------------------------
# Fridge photo extraction
# -----------------------------
def extract_ingredients_from_image(image_file) -> Dict:
    """
    Send a fridge/pantry photo to GPT-4o vision and extract:
    - A list of visible ingredients
    - 1-2 suggested cuisines inferred from those ingredients
    """
    client = get_openai_client()
    image_bytes = image_file.read()
    b64_img = base64.b64encode(image_bytes).decode("utf-8")

    # Detect mime type from first bytes
    mime = "image/jpeg"
    if image_bytes[:4] == b"\x89PNG":
        mime = "image/png"
    elif image_bytes[:4] == b"RIFF":
        mime = "image/webp"

    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=500,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Look at this fridge or pantry photo. "
                            "List every visible food ingredient. "
                            "Also infer 1-2 cuisines these ingredients could best support. "
                            "Respond ONLY with valid JSON — no markdown, no explanation:\n"
                            '{"ingredients": ["ingredient1", "ingredient2", ...], '
                            '"suggested_cuisines": ["Cuisine1", "Cuisine2"]}'
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64_img}"},
                    },
                ],
            }
        ],
    )

    raw = response.choices[0].message.content.strip()
    return extract_json_object(raw)


# -----------------------------
# Iterative refinement
# -----------------------------
def generate_refined_recipe(
    current_recipe: Dict,
    blueprint: Dict,
    retrieved_df: pd.DataFrame,
    refinements: Dict,
) -> Dict:
    """
    Re-generate the recipe with structured user feedback applied as hard constraints.
    refinements keys: spice_delta (-2..+2), complexity_delta (-2..+2), cuisine_swap (str|"None")
    """
    client = get_openai_client()
    rag_context = build_rag_context(retrieved_df)

    spice_delta = refinements.get("spice_delta", 0)
    complexity_delta = refinements.get("complexity_delta", 0)
    cuisine_swap = refinements.get("cuisine_swap", "None")

    spice_label = {
        -2: "much milder",
        -1: "milder",
        0: "same spice level",
        1: "spicier",
        2: "much spicier",
    }.get(spice_delta, "same spice level")
    complexity_label = {
        -2: "much simpler (3-4 steps max)",
        -1: "simpler",
        0: "same complexity",
        1: "more elaborate",
        2: "much more elaborate (8+ steps)",
    }.get(complexity_delta, "same complexity")

    refinement_instructions = []
    if spice_delta != 0:
        refinement_instructions.append(f"Adjust spice level to be {spice_label}.")
    if complexity_delta != 0:
        refinement_instructions.append(f"Adjust complexity to be {complexity_label}.")
    if cuisine_swap and cuisine_swap != "None":
        refinement_instructions.append(
            f"Shift the flavor profile toward {cuisine_swap} cuisine."
        )

    if not refinement_instructions:
        return current_recipe

    refinement_block = "\n".join(f"- {r}" for r in refinement_instructions)
    current_json = json.dumps(
        {
            k: current_recipe.get(k)
            for k in ["title", "ingredients", "steps", "why_this_remix"]
        },
        indent=2,
    )

    cuisine_label = title_case_join(blueprint["base_cuisines"])
    diet = blueprint.get("diet", "None")
    allergy = blueprint.get("allergy", "None")
    max_time = blueprint.get("estimated_time", 30)

    prompt = f"""You are RecipeRemix, a creative culinary AI.
The user wants to refine an existing recipe based on structured feedback.

=== CURRENT RECIPE ===
{current_json}

=== RETRIEVED RECIPE CONTEXT ===
{rag_context}

=== REFINEMENT INSTRUCTIONS ===
{refinement_block}

=== HARD CONSTRAINTS ===
- Diet: {diet if diet != "None" else "No restriction"}
- Allergy: Never include {allergy} ingredients.{"" if allergy != "None" else " No restriction."}
- Max time: {max_time} minutes
- Cuisine blend stays: {cuisine_label} (unless cuisine shift is requested above)

=== OUTPUT FORMAT ===
Respond ONLY with a valid JSON object matching this schema exactly:
{{
  "title": "string",
  "description": "string",
  "cuisine_mix": ["string"],
  "estimated_time": number,
  "difficulty": "Easy|Medium|Hard",
  "servings": 4,
  "ingredients": ["string"],
  "steps": ["string"],
  "why_this_remix": "string",
  "inspired_by": {json.dumps(blueprint.get("inspired_by", []))},
  "nutrition_per_serving": null,
  "chef_tip": "string"
}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.choices[0].message.content.strip()
        result = extract_json_object(raw)
        result.setdefault("cuisine_mix", blueprint["base_cuisines"])
        result.setdefault("inspired_by", blueprint.get("inspired_by", []))
        result.setdefault("estimated_time", blueprint["estimated_time"])
        result.setdefault("difficulty", "Medium")
        result.setdefault("servings", 4)
        result.setdefault("nutrition_per_serving", None)
        result.setdefault("chef_tip", "")
        return result
    except Exception as e:
        st.warning(f"Refinement failed ({e}). Returning current recipe.")
        return current_recipe


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.markdown(
    "<h1 style='font-size:2.2rem; margin-bottom:0; margin-top:0; padding-bottom:0'>RecipeRemix</h1>",
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    "<h2 style='margin-top:0.2rem; font-weight:400; padding-bottom:0'>A retrieval-grounded creative recipe remix generator</h2>",
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    "<hr style='margin-top:1rem; margin-bottom:1rem'>", unsafe_allow_html=True
)
st.sidebar.header("User Ingredients Input")

# Photo uploader
fridge_photo = st.sidebar.file_uploader(
    "Upload a fridge or pantry photo make sure it shows all ingredients (optional)",
    type=["jpg", "jpeg", "png", "webp"],
)
if fridge_photo is not None:
    if st.sidebar.button("Extract ingredients from photo"):
        with st.sidebar:
            with st.spinner("Analyzing photo with GPT-4o vision..."):
                try:
                    extracted = extract_ingredients_from_image(fridge_photo)
                    ings = extracted.get("ingredients", [])
                    suggested = extracted.get("suggested_cuisines", [])
                    st.session_state["fridge_ingredients"] = ", ".join(ings)
                    st.session_state["fridge_cuisines"] = suggested
                    st.success(f"Extracted {len(ings)} ingredient(s).")
                except Exception as img_err:
                    st.error(f"Photo analysis failed: {img_err}")

default_ingredients = (
    st.session_state.get("fridge_ingredients") or "chicken, garlic, onion"
)
user_ingredients_text = st.sidebar.text_area(
    "Ingredients (comma-separated)",
    value=default_ingredients,
)

diet = st.sidebar.selectbox("Dietary preference", ["None", "Vegetarian", "Vegan"])
allergy = st.sidebar.selectbox(
    "Allergy", ["None", "nuts", "dairy", "gluten", "shellfish", "egg"]
)
max_time = st.sidebar.slider("Maximum cooking time (minutes)", 10, 120, 30)

st.sidebar.header("Recipe Remix by Cuisine")
cuisine_options = ["None"] + sorted(CUISINE_KEYWORDS.keys())

# Pre-select cuisines suggested by fridge photo if available
fridge_cuisines = st.session_state.get("fridge_cuisines", [])


def _cuisine_index(suggestion_idx: int) -> int:
    if suggestion_idx < len(fridge_cuisines):
        c = fridge_cuisines[suggestion_idx]
        if c in cuisine_options:
            return cuisine_options.index(c)
    fallback = suggestion_idx + 1
    return min(fallback, len(cuisine_options) - 1)


cuisine_1 = st.sidebar.selectbox("Cuisine 1", cuisine_options, index=_cuisine_index(0))
cuisine_2 = st.sidebar.selectbox("Cuisine 2", cuisine_options, index=_cuisine_index(1))

if fridge_cuisines:
    st.sidebar.caption(f"Cuisines suggested from photo: {', '.join(fridge_cuisines)}")

run_button = st.sidebar.button("Generate Recipe Remix")

# Container reserved at the top — retrieved recipes always render here first
retrieved_container = st.container()

# Generation output renders below
generation_container = st.container()


def _render_retrieved_rows(rows, target):
    """Render retrieved inspiration recipes into *target* container."""
    with target:
        st.markdown("## Retrieved Inspiration Recipes")
        for row in rows:
            title = row.get("title", "Untitled Recipe")
            with st.expander(title):
                show_recipe_image(row.get("image_name", ""))
                st.write(f"**Cuisine:** {row.get('cuisine_inferred', 'Fusion')}")
                st.write(
                    f"**Estimated Time:** {int(float(row.get('estimated_dataset_time', 0)))} min"
                )
                description_value = re.sub(
                    r"<[^>]+>", "", str(row.get("description", ""))
                ).strip()
                if description_value:
                    st.write(f"**Description:** {description_value}")
                qty_text = str(row.get("ingredients_quantity", "")).strip()
                ing_text = str(row.get("ingredients", "")).strip()
                PREP_WORDS = r"(?i),\s*(chopped|sliced|diced|minced|crushed|grated|halved|quartered|peeled|trimmed|rinsed|cooked|frozen|toasted|optional|divided|separated|cut|torn|shredded)"
                raw_list = [
                    i.strip().lstrip("•").strip()
                    for i in (qty_text or ing_text).split("|")
                    if i.strip()
                ]
                ing_list = [re.sub(PREP_WORDS, r" \1", i) for i in raw_list if i]
                if ing_list:
                    st.markdown("**Ingredients:**")
                    for ing in ing_list:
                        st.markdown(f"- {ing}")
                instr_text = str(row.get("instructions", "")).strip()
                instr_list = [
                    s.strip()
                    for s in re.split(r"(?<=[.!?])\s+", instr_text)
                    if s.strip()
                ]
                if instr_list:
                    st.markdown("**Instructions:**")
                    for i, step in enumerate(instr_list, 1):
                        st.write(f"{i}. {step}")


# -----------------------------
# Main app logic
# -----------------------------
if run_button:
    try:
        df = load_data("recipes_cleaned.csv")
        _ = build_index("recipes_cleaned.csv")

        user_ingredients = parse_user_ingredients(user_ingredients_text)
        requested_cuisines = [c for c in [cuisine_1, cuisine_2] if c != "None"]

        if not user_ingredients:
            st.warning("Please enter at least one ingredient.")
            st.stop()

        # Retrieval
        retrieved = retrieve_recipes(
            df=df,
            user_ingredients=user_ingredients,
            diet=diet,
            allergy=allergy,
            max_time=max_time,
            cuisines=requested_cuisines,
            top_k=5,
        )

        if retrieved.empty:
            st.error(
                "No matching recipes were found after applying the current filters."
            )
            st.stop()

        # Save retrieved recipes and show them immediately — before generation starts
        st.session_state["retrieved"] = retrieved
        st.session_state["retrieved_rows"] = retrieved.to_dict("records")
        _render_retrieved_rows(st.session_state["retrieved_rows"], retrieved_container)

        # Build blueprint
        blueprint = build_blueprint(
            user_ingredients=user_ingredients,
            diet=diet,
            allergy=allergy,
            max_time=max_time,
            cuisine_1=cuisine_1,
            cuisine_2=cuisine_2,
            retrieved_df=retrieved,
        )
        # AI recipe generation

        with st.spinner("Generating creative recipe remix ..."):
            remix_recipe = generate_recipe_remix(blueprint, retrieved_df=retrieved)

        remix_report = validate_recipe(
            remix_recipe,
            user_ingredients=user_ingredients,
            diet=diet,
            allergy=allergy,
            max_time=max_time,
            cuisines=blueprint["base_cuisines"],
        )
        if not remix_report["overall_pass"]:
            remix_recipe = revise_recipe_from_report(
                remix_recipe, blueprint, remix_report
            )
            remix_report = validate_recipe(
                remix_recipe,
                user_ingredients=user_ingredients,
                diet=diet,
                allergy=allergy,
                max_time=max_time,
                cuisines=blueprint["base_cuisines"],
            )

        # Auto-generate the dish image alongside the recipe
        st.session_state["generated_recipe_image"] = None
        st.session_state["generated_recipe_prompt"] = ""
        with st.spinner("Generating dish image..."):
            try:
                img, img_prompt = generate_recipe_image(remix_recipe, blueprint)
                st.session_state["generated_recipe_image"] = img
                st.session_state["generated_recipe_prompt"] = img_prompt
            except Exception as img_err:
                st.warning(f"Image generation failed: {img_err}")

        # Save recipe + blueprint so page stays intact on rerun
        st.session_state["remix_recipe"] = remix_recipe
        st.session_state["remix_report"] = remix_report
        st.session_state["blueprint"] = blueprint
        st.session_state["user_ingredients"] = user_ingredients

    except FileNotFoundError:
        st.error("recipes_cleaned.csv was not found in the same folder as app.py.")
    except Exception as e:
        st.exception(e)

# -----------------------------
# Retrieved recipes — always rendered first into the top container
# -----------------------------
if "retrieved_rows" in st.session_state and st.session_state["retrieved_rows"]:
    _render_retrieved_rows(st.session_state["retrieved_rows"], retrieved_container)

# -----------------------------
# Generated recipe — rendered in the container below retrieved recipes
# -----------------------------
if "remix_recipe" in st.session_state:
    remix_recipe = st.session_state["remix_recipe"]
    remix_report = st.session_state["remix_report"]
    blueprint = st.session_state["blueprint"]
    retrieved = st.session_state.get("retrieved", pd.DataFrame())

    with generation_container:
        st.markdown("---")
        st.markdown("## RecipeRemix Agent Output")
        display_recipe(remix_recipe, show_image=True, blueprint=blueprint)

        # Iterative refinement
        st.markdown("---")
        st.markdown("## Refine This Recipe")
        st.caption(
            "Rate specific axes and regenerate — constraints are applied structurally, not just as chat."
        )

        ref_col1, ref_col2, ref_col3 = st.columns(3)
        with ref_col1:
            spice_delta = st.slider(
                "Spice level",
                -2,
                2,
                0,
                help="-2 = much milder  |  0 = keep as-is  |  +2 = much spicier",
                format="%+d",
            )
        with ref_col2:
            complexity_delta = st.slider(
                "Complexity",
                -2,
                2,
                0,
                help="-2 = much simpler  |  0 = keep as-is  |  +2 = much more elaborate",
                format="%+d",
            )
        with ref_col3:
            cuisine_swap = st.selectbox(
                "Shift cuisine toward",
                ["None"] + blueprint.get("base_cuisines", []),
                help="Nudge the flavor profile toward one of your selected cuisines.",
            )

        if st.button("Refine Recipe"):
            refinements = {
                "spice_delta": spice_delta,
                "complexity_delta": complexity_delta,
                "cuisine_swap": cuisine_swap,
            }
            if spice_delta == 0 and complexity_delta == 0 and cuisine_swap == "None":
                st.info(
                    "Move at least one slider or select a cuisine to apply refinements."
                )
            else:
                with st.spinner("Refining recipe with your feedback..."):
                    refined = generate_refined_recipe(
                        remix_recipe, blueprint, retrieved, refinements
                    )
                refined_report = validate_recipe(
                    refined,
                    user_ingredients=st.session_state.get("user_ingredients", []),
                    diet=blueprint.get("diet", "None"),
                    allergy=blueprint.get("allergy", "None"),
                    max_time=blueprint.get("estimated_time", 999),
                    cuisines=blueprint.get("base_cuisines", []),
                )
                st.session_state["refined_recipe"] = refined
                st.session_state["refined_report"] = refined_report
                st.session_state["refined_recipe_image"] = None
                with st.spinner("Generating dish image for refined recipe..."):
                    try:
                        refined_img, _ = generate_recipe_image(refined, blueprint)
                        st.session_state["refined_recipe_image"] = refined_img
                    except Exception as img_err:
                        st.warning(f"Image generation failed: {img_err}")

        # Show refined recipe
        if "refined_recipe" in st.session_state:
            refined_recipe = st.session_state["refined_recipe"]
            refined_report = st.session_state["refined_report"]
            refined_img = st.session_state.get("refined_recipe_image")

            st.markdown("---")
            st.markdown("## Refined Recipe")
            display_recipe(
                refined_recipe,
                show_image=True,
                blueprint=blueprint,
                image=refined_img,
            )
