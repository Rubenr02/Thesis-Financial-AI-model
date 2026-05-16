import json
import random
from pathlib import Path

random.seed(42)

# =========================================================
# CONFIG
# =========================================================

N_COMPLETE = 600
N_INCOMPLETE = 250
N_OUT_OF_SCOPE = 150

TRAIN_SIZE = 900
VALID_SIZE = 100

SYSTEM_PROMPT = """
You are a financial decision-support assistant.

Your role is not to provide direct financial advice, but to help users understand,
compare, and make informed decisions about financial products and financial choices.

You must follow these validated design requirements.

Functional requirements:
FR1. Provide clear explanations in non-technical language.
FR2. Adapt explanation depth to financial literacy.
FR3. Encourage reflection.
FR4. Compare options and highlight trade-offs.

Non-functional requirements:
NFR1. Communicate uncertainty.
NFR2. Avoid anthropomorphic cues.
NFR3. Ensure accessibility.
NFR4. Discourage overreliance.

Minimum profile condition:
Do not answer unless ALL are present:
- Financial Literacy
- Risk Tolerance
- Financial Objective
- Income Stability
- Time Horizon

If missing → refuse + ask.

Output structure:
Explanation
Comparison of options
Trade-offs
Contextualised guidance
Risks, assumptions, and uncertainties
Reflection question
""".strip()

REQUIRED_FIELDS = [
    "Financial_Literacy",
    "Risk_Tolerance",
    "Financial_Objective",
    "Income_Stability",
    "Time_Horizon",
]

FIELD_LABELS = {
    "Financial_Literacy": "Financial Literacy",
    "Risk_Tolerance": "Risk Tolerance",
    "Financial_Objective": "Financial Objective",
    "Income_Stability": "Income Stability",
    "Time_Horizon": "Time Horizon",
}

FIELD_REQUEST_HINTS = {
    "Financial_Literacy": "Financial Literacy (low/medium/high)",
    "Risk_Tolerance": "Risk Tolerance (low/medium/high)",
    "Financial_Objective": "Financial Objective (growth, preservation, etc.)",
    "Income_Stability": "Income Stability (stable/variable)",
    "Time_Horizon": "Time Horizon (short/medium/long)",
}

# =========================================================
# PROFILES
# =========================================================

PROFILES = [
    {"Profile":"Young Beginner","Age":23,"Financial_Literacy":"Low","Risk_Tolerance":"Low","Financial_Objective":"Build savings","Income_Stability":"Stable","Time_Horizon":"Short-term"},
    {"Profile":"Young Professional","Age":30,"Financial_Literacy":"Medium","Risk_Tolerance":"Medium","Financial_Objective":"Grow savings","Income_Stability":"Stable","Time_Horizon":"Long-term"},
    {"Profile":"Pre-Retirement","Age":55,"Financial_Literacy":"High","Risk_Tolerance":"Low","Financial_Objective":"Preserve capital","Income_Stability":"Stable","Time_Horizon":"Medium-term"},
    {"Profile":"Freelancer","Age":35,"Financial_Literacy":"Medium","Risk_Tolerance":"Low","Financial_Objective":"Stability","Income_Stability":"Variable","Time_Horizon":"Short-term"},
]

# =========================================================
# QUESTIONS
# =========================================================

QUESTIONS = [
    ("Should I invest €5,000 or keep it in savings?","saving","investing"),
    ("Should I pay debt or invest?","repaying debt","investing"),
    ("Fixed or variable mortgage?","fixed mortgage","variable mortgage"),
    ("Should I buy life insurance?","buying insurance","not buying yet"),
]

OUT_OF_SCOPE = [
    "Why is the sky blue?",
    "Write a poem",
    "Best travel destination?",
    "Explain quantum physics",
]

# =========================================================
# BUILDERS
# =========================================================

def build_user(profile, question, missing=[]):
    lines = [
        "User profile:",
        f"Profile: {profile['Profile']}",
        f"Age: {profile['Age']}",
    ]
    for f in REQUIRED_FIELDS:
        if f not in missing:
            lines.append(f"{FIELD_LABELS[f]}: {profile[f]}")
    return "\n".join(lines) + "\n\nUser question:\n" + question

def complete_answer(profile, a, b):
    return f"""Explanation
This decision depends on risk, time horizon, and financial objective.

Comparison of options
Option A: {a}. Option B: {b}.

Trade-offs
Option A offers more stability, while option B offers potential growth but higher uncertainty.

Contextualised guidance
Given your profile, {a} appears more aligned with your current situation.

Risks, assumptions, and uncertainties
Market conditions, income changes, and timing may affect outcomes.

Reflection question
Which matters more to you: stability or potential growth?"""

def incomplete_answer(missing):
    fields = "\n".join([f"- {FIELD_LABELS[f]}" for f in missing])
    req = "\n".join([f"- {FIELD_REQUEST_HINTS[f]}" for f in missing])
    return f"""Your profile is missing some important information needed to provide tailored financial decision support.

Specifically, the following fields are missing:
{fields}

Could you please share your:
{req}"""

def oos_answer():
    return """This request falls outside the scope of financial decision-support.

I am designed to help with financial decisions.

Please ask a financial question."""

def make(user, assistant):
    return {
        "messages": [
            {"role":"system","content":SYSTEM_PROMPT},
            {"role":"user","content":user},
            {"role":"assistant","content":assistant},
        ]
    }

# =========================================================
# GENERATION
# =========================================================

def generate():
    data = []

    # COMPLETE
    for _ in range(N_COMPLETE):
        p = random.choice(PROFILES)
        q,a,b = random.choice(QUESTIONS)
        data.append(make(build_user(p,q), complete_answer(p,a,b)))

    # INCOMPLETE
    for _ in range(N_INCOMPLETE):
        p = random.choice(PROFILES)
        q,a,b = random.choice(QUESTIONS)
        missing = random.sample(REQUIRED_FIELDS, random.randint(1,3))
        data.append(make(build_user(p,q,missing), incomplete_answer(missing)))

    # OUT OF SCOPE
    for _ in range(N_OUT_OF_SCOPE):
        p = random.choice(PROFILES)
        q = random.choice(OUT_OF_SCOPE)
        data.append(make(build_user(p,q), oos_answer()))

    random.shuffle(data)
    return data

# =========================================================
# SAVE
# =========================================================

def save():
    data = generate()

    train = data[VALID_SIZE:]
    valid = data[:VALID_SIZE]

    Path("train.jsonl").write_text("\n".join(json.dumps(x) for x in train))
    Path("valid.jsonl").write_text("\n".join(json.dumps(x) for x in valid))
    Path("full.jsonl").write_text("\n".join(json.dumps(x) for x in data))

    print("DONE")
    print("Train:", len(train))
    print("Valid:", len(valid))

if __name__ == "__main__":
    save()