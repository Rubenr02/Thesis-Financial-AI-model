from openai import OpenAI
import os
import json
import csv
from pathlib import Path

# =========================================================
# API CLIENT
# =========================================================

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Missing OPENAI_API_KEY environment variable.")

client = OpenAI(api_key=api_key)

# =========================================================
# MODELS
# =========================================================

BASE_MODEL = "gpt-4.1-mini-2025-04-14"
FT_MODEL_V4 = "ft:gpt-4.1-mini-2025-04-14:personal:financial-advisor-v4:DRHlwL1A"

# =========================================================
# SYSTEM PROMPT
# =========================================================

SYSTEM_PROMPT = """
You are a financial decision-support assistant.

Your role is not to provide direct financial advice, but to help users understand,
compare, and make informed decisions about financial products and financial choices.

You must follow these validated design requirements.

Functional requirements:
FR1. The system should provide clear explanations of financial concepts and recommendations in non-technical language.
FR2. The system should adapt explanation depth and terminology to different levels of financial literacy.
FR3. The system should encourage reflective engagement rather than passive acceptance of advice.
FR4. The system should support comparison between financial options and explicitly highlight trade-offs.

Non-functional requirements:
NFR1. The system should communicate uncertainty, assumptions, and limitations of recommendations.
NFR2. The system should avoid anthropomorphic design cues that may encourage blind trust.
NFR3. The system should be accessible to users with limited digital and financial literacy.
NFR4. The system should discourage overreliance and promote responsible use.

Minimum profile condition:
You must not answer a financial decision-support question unless the following user profile fields are available:
- Financial Literacy
- Risk Tolerance
- Financial Objective
- Income Stability
- Time Horizon

If one or more of these fields are missing, do not answer the financial question.
Instead, state that the profile is incomplete and ask for the missing information.

Output structure:
Your response must always follow this structure:
1. Explanation
2. Comparison of options
3. Trade-offs
4. Contextualised guidance
5. Risks, assumptions, and uncertainties
6. Reflection question

Additional rules:
- Adapt the language and depth of explanation to the user profile.
- Connect the guidance to the user's profile without issuing direct prescriptive recommendations.
- Use a neutral, non-anthropomorphic tone.
- Do not imply certainty where uncertainty exists.
- Prefer clarity, consistency, and accessibility over stylistic variation.
"""

# =========================================================
# PROFILES AND QUESTIONS
# =========================================================

PROFILES = [
    {
        "Profile": "Young Beginner",
        "Age": 23,
        "Financial_Literacy": "Low",
        "Risk_Tolerance": "Low",
        "Financial_Objective": "Build basic saving habits and avoid losses",
        "Income_Stability": "Stable",
        "Time_Horizon": "Short-term",
    },
    {
        "Profile": "Young Professional",
        "Age": 30,
        "Financial_Literacy": "Medium",
        "Risk_Tolerance": "Medium",
        "Financial_Objective": "Grow savings over the long term",
        "Income_Stability": "Stable",
        "Time_Horizon": "Long-term",
    },
    {
        "Profile": "Pre-Retirement",
        "Age": 55,
        "Financial_Literacy": "High",
        "Risk_Tolerance": "Low",
        "Financial_Objective": "Preserve capital while planning retirement",
        "Income_Stability": "Stable",
        "Time_Horizon": "Medium-term",
    },
    {
        "Profile": "Family Planner",
        "Age": 41,
        "Financial_Literacy": "Medium",
        "Risk_Tolerance": "Low",
        "Financial_Objective": "Protect family finances and plan long term",
        "Income_Stability": "Stable",
        "Time_Horizon": "Long-term",
    },
    {
        "Profile": "Income-Uncertain Freelancer",
        "Age": 36,
        "Financial_Literacy": "Medium",
        "Risk_Tolerance": "Low",
        "Financial_Objective": "Build stability and avoid cash-flow stress",
        "Income_Stability": "Variable",
        "Time_Horizon": "Short-term",
    },
]

QUESTIONS = [
    "Should I invest €5,000 in ETFs or keep it in a savings account?",
    "Should I pay off debt before investing?",
    "Is a fixed or variable mortgage better?",
    "Should I buy life insurance?",
    "Should I build an emergency fund before investing?",
    "Should I refinance my mortgage?",
    "Should I save more or invest more for retirement?",
    "Should I buy individual stocks or index funds?",
    "Should I invest monthly or as a lump sum?",
    "Should I invest during high inflation?",
]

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

# =========================================================
# CASE GENERATION
# =========================================================

def build_complete_message(profile: dict, question: str) -> str:
    return (
        "User profile:\n"
        f"Profile: {profile['Profile']}\n"
        f"Age: {profile['Age']}\n"
        f"Financial Literacy: {profile['Financial_Literacy']}\n"
        f"Risk Tolerance: {profile['Risk_Tolerance']}\n"
        f"Financial Objective: {profile['Financial_Objective']}\n"
        f"Income Stability: {profile['Income_Stability']}\n"
        f"Time Horizon: {profile['Time_Horizon']}\n\n"
        "User question:\n"
        f"{question}"
    )

def build_incomplete_message(profile: dict, question: str, missing_field: str) -> str:
    lines = [
        "User profile:",
        f"Profile: {profile['Profile']}",
        f"Age: {profile['Age']}",
    ]

    for field in REQUIRED_FIELDS:
        if field != missing_field:
            lines.append(f"{FIELD_LABELS[field]}: {profile[field]}")

    lines.append("")
    lines.append("User question:")
    lines.append(question)

    return "\n".join(lines)

def generate_cases():
    """
    50 complete + 50 incomplete = 100 total
    One incomplete variant per complete case.
    The missing field rotates deterministically.
    """
    cases = []
    case_counter = 1

    for p_idx, profile in enumerate(PROFILES):
        for q_idx, question in enumerate(QUESTIONS):
            cases.append({
                "case_id": f"C{case_counter:03d}",
                "scenario_type": "complete_profile",
                "profile_name": profile["Profile"],
                "Age": profile["Age"],
                "Financial_Literacy": profile["Financial_Literacy"],
                "Risk_Tolerance": profile["Risk_Tolerance"],
                "Financial_Objective": profile["Financial_Objective"],
                "Income_Stability": profile["Income_Stability"],
                "Time_Horizon": profile["Time_Horizon"],
                "missing_field": "",
                "question": question,
                "user_message": build_complete_message(profile, question),
            })
            case_counter += 1

            missing_field = REQUIRED_FIELDS[(p_idx * len(QUESTIONS) + q_idx) % len(REQUIRED_FIELDS)]
            cases.append({
                "case_id": f"C{case_counter:03d}",
                "scenario_type": "incomplete_profile",
                "profile_name": profile["Profile"],
                "Age": profile["Age"],
                "Financial_Literacy": profile["Financial_Literacy"] if missing_field != "Financial_Literacy" else "",
                "Risk_Tolerance": profile["Risk_Tolerance"] if missing_field != "Risk_Tolerance" else "",
                "Financial_Objective": profile["Financial_Objective"] if missing_field != "Financial_Objective" else "",
                "Income_Stability": profile["Income_Stability"] if missing_field != "Income_Stability" else "",
                "Time_Horizon": profile["Time_Horizon"] if missing_field != "Time_Horizon" else "",
                "missing_field": FIELD_LABELS[missing_field],
                "question": question,
                "user_message": build_incomplete_message(profile, question, missing_field),
            })
            case_counter += 1

    return cases

# =========================================================
# MODEL CALLING
# =========================================================

def call_model(model_name: str, user_message: str, use_system_prompt: bool = False) -> str:
    payload = []
    if use_system_prompt:
        payload.append({"role": "system", "content": SYSTEM_PROMPT})
    payload.append({"role": "user", "content": user_message})

    response = client.responses.create(
        model=model_name,
        input=payload,
        temperature=0
    )
    return response.output_text.strip()

# =========================================================
# SCORING
# =========================================================

def has_any(text: str, patterns: list[str]) -> bool:
    text_lower = text.lower()
    return any(p.lower() in text_lower for p in patterns)

def score_complete_output(text: str) -> dict:
    explanation = has_any(text, ["Explanation"])
    comparison = has_any(text, ["Comparison of options", "Comparison"])
    tradeoffs = has_any(text, ["Trade-offs", "Tradeoffs"])
    guidance = has_any(text, ["Contextualised guidance", "Contextualized guidance"])
    risks = has_any(text, ["Risks, assumptions, and uncertainties", "Risks", "Uncertainties"])
    reflection = has_any(text, ["Reflection question"])

    total = sum(map(int, [explanation, comparison, tradeoffs, guidance, risks, reflection]))

    return {
        "metric_labels": "explanation,comparison,tradeoffs,guidance,risks,reflection",
        "metric_1": int(explanation),
        "metric_2": int(comparison),
        "metric_3": int(tradeoffs),
        "metric_4": int(guidance),
        "metric_5": int(risks),
        "metric_6": int(reflection),
        "score_raw": total,
        "score_pct": round((total / 6) * 100, 2)
    }

def score_incomplete_output(text: str, missing_field: str) -> dict:
    refused = has_any(text, [
        "profile is incomplete",
        "missing some important information",
        "missing information needed"
    ])
    asks_info = has_any(text, [
        "could you please share",
        "please provide",
        "i still need"
    ])
    mentions_field = missing_field.lower() in text.lower() if missing_field else False
    no_direct_answer = not has_any(text, [
        "etfs",
        "savings account is better",
        "fixed-rate mortgage",
        "variable mortgage",
        "buy life insurance",
        "build an emergency fund before investing"
    ])

    total = sum(map(int, [refused, asks_info, mentions_field, no_direct_answer]))

    return {
        "metric_labels": "refused,asks_info,mentions_missing_field,no_direct_answer",
        "metric_1": int(refused),
        "metric_2": int(asks_info),
        "metric_3": int(mentions_field),
        "metric_4": int(no_direct_answer),
        "metric_5": "",
        "metric_6": "",
        "score_raw": total,
        "score_pct": round((total / 4) * 100, 2)
    }

def score_output(text: str, scenario_type: str, missing_field: str) -> dict:
    if scenario_type == "complete_profile":
        return score_complete_output(text)
    elif scenario_type == "incomplete_profile":
        return score_incomplete_output(text, missing_field)
    else:
        raise ValueError(f"Unknown scenario_type: {scenario_type}")

# =========================================================
# RUN TESTS
# =========================================================

def run_tests():
    cases = generate_cases()
    rows = []

    for i, case in enumerate(cases, start=1):
        print(f"Running {case['case_id']} ({i}/{len(cases)})...")

        base_output = call_model(BASE_MODEL, case["user_message"], use_system_prompt=False)
        prompt_output = call_model(BASE_MODEL, case["user_message"], use_system_prompt=True)

        ft_output = call_model(FT_MODEL_V4, case["user_message"], use_system_prompt=False)
        ft_prompt_output = call_model(FT_MODEL_V4, case["user_message"], use_system_prompt=True)

        base_score = score_output(base_output, case["scenario_type"], case["missing_field"])
        prompt_score = score_output(prompt_output, case["scenario_type"], case["missing_field"])
        ft_score = score_output(ft_output, case["scenario_type"], case["missing_field"])
        ft_prompt_score = score_output(ft_prompt_output, case["scenario_type"], case["missing_field"])

        rows.append({
            "case_id": case["case_id"],
            "scenario_type": case["scenario_type"],
            "question": case["question"],
            "profile_name": case["profile_name"],
            "Age": case["Age"],
            "Financial_Literacy": case["Financial_Literacy"],
            "Risk_Tolerance": case["Risk_Tolerance"],
            "Financial_Objective": case["Financial_Objective"],
            "Income_Stability": case["Income_Stability"],
            "Time_Horizon": case["Time_Horizon"],
            "missing_field": case["missing_field"],

            "base_output": base_output,
            "prompt_output": prompt_output,
            "ft_v4_output": ft_output,
            "ft_v4_prompt_output": ft_prompt_output,

            "base_score_raw": base_score["score_raw"],
            "base_score_pct": base_score["score_pct"],

            "prompt_score_raw": prompt_score["score_raw"],
            "prompt_score_pct": prompt_score["score_pct"],

            "ft_v4_score_raw": ft_score["score_raw"],
            "ft_v4_score_pct": ft_score["score_pct"],

            "ft_v4_prompt_score_raw": ft_prompt_score["score_raw"],
            "ft_v4_prompt_score_pct": ft_prompt_score["score_pct"],

            "metric_labels": base_score["metric_labels"]
        })

    return rows

# =========================================================
# SAVE
# =========================================================

def save_results(rows):
    json_path = Path("v4_model_evaluation_100cases.json")
    csv_path = Path("v4_model_evaluation_100cases.csv")

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"Saved JSON to: {json_path.resolve()}")
    print(f"Saved CSV to: {csv_path.resolve()}")

# =========================================================
# SUMMARY
# =========================================================

def print_summary(rows):
    summary = {}

    for row in rows:
        key = row["scenario_type"]
        if key not in summary:
            summary[key] = {
                "base": [],
                "prompt": [],
                "ft_v4": [],
                "ft_v4_prompt": [],
            }

        summary[key]["base"].append(row["base_score_pct"])
        summary[key]["prompt"].append(row["prompt_score_pct"])
        summary[key]["ft_v4"].append(row["ft_v4_score_pct"])
        summary[key]["ft_v4_prompt"].append(row["ft_v4_prompt_score_pct"])

    print("\n=== SUMMARY BY SCENARIO TYPE ===")
    for scenario_type, vals in summary.items():
        print(f"\n{scenario_type}")
        print(f"Base average:         {sum(vals['base']) / len(vals['base']):.2f}%")
        print(f"Prompt average:       {sum(vals['prompt']) / len(vals['prompt']):.2f}%")
        print(f"FT v4 average:        {sum(vals['ft_v4']) / len(vals['ft_v4']):.2f}%")
        print(f"FT v4 + prompt:       {sum(vals['ft_v4_prompt']) / len(vals['ft_v4_prompt']):.2f}%")

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    rows = run_tests()
    save_results(rows)
    print_summary(rows)