# RecipeRemix
**A retrieval-grounded creative recipe remix generator**

RecipeRemix is not just a standard recipe finder but a computational creative AI system that generates novel yet cookable fusion-remix recipes from user-provided ingredients and preferences such as allergies, dietary restrictions, and time limits. 

---

## Features

- Upload a fridge photo or type ingredients manually
- Dietary preference and allergy filtering
- Time constraint slider (10–120 min)
- Blend two cuisines from 17 options
- AI-generated recipe with ingredients, steps, chef tip, and nutrition
- DALL-E 3 food photography
- Iterative refinement via feedback

---

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Create a `.env` file and add api key in**
```
OPENAI_API_KEY=your_key_here
or using mine
OPENAI_API_KEY = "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"
SPOONACULAR_API_KEY = "c7bb69beaf6e4363a686ef38c7a354b1"
```

**3. Run(Might take a while for the first time running)
**
```bash
streamlit run app.py
```

---

## Project Structure

```
RecipeRemix/
├── app.py                  # Main Streamlit app
├── fetch_spoonacular.py    # Data collection script
├── recipes_cleaned.csv     # Recipe dataset (17 cuisines)
├── requirements.txt        # Dependencies for this
├── .streamlit              # Store secret 
└── .env                    # API keys (not committed)
```

---

## AI Techniques

| Technique | Purpose |

| TF-IDF + cosine similarity | Recipe retrieval |
| Rule-based scoring | Cuisine, diet, time filtering |
| Blueprint synthesis | Extracts flavor profile and methods from retrieved recipes |
| RAG + GPT-4o-mini | Grounded recipe generation |
| GPT-4o vision | Ingredient extraction from fridge photos |
| DALL-E 3 | Food photography generation |
