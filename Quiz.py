import pandas as pd
import numpy as np

# ============================================
# QUESTIONNAIRE DATA
# ============================================

questions_section1 = [
    "Do you have a strong interest in collecting information about specific categories (e.g., types of cars, birds, trains)?",
    "Do you prefer to focus on one specific topic rather than engaging in various subjects?",
    "Do you find classification systems (e.g., tables, lists, categorizations) particularly appealing?",
    "Do you usually have repetitive patterns in your behavior or thinking?",
    "Does change in your daily routine cause significant distress?"
]

questions_section2 = [
    "Can you easily tell how someone is feeling just by looking at their facial expression?",
    "Do you notice subtle changes in other people's tone of voice?",
    "Can you predict how others might react in specific situations?",
    "Is it easy for you to understand body language (e.g., gestures, hand movements)?",
    "Do you usually understand whether others are joking or being serious?"
]

questions_section3 = [
    "Do you find it difficult to figure out people's real intentions?",
    "Do you often misunderstand the hidden meaning behind what others say?",
    "Do you have trouble telling if someone is deceiving you?",
    "In group settings, is it hard for you to understand each person's role and purpose?",
    "Do you usually fail to understand why people behave in certain ways?"
]

# ============================================
# SCORING OPTIONS
# ============================================

options = ["Never", "Rarely", "Sometimes", "Often", "Always"]

# Score mapping for Section 1 and 3 (0-4)
score_map_normal = {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Always": 4}

# Score mapping for Section 2 (reverse: 4-0)
score_map_reverse = {"Never": 4, "Rarely": 3, "Sometimes": 2, "Often": 1, "Always": 0}

# ============================================
# COLLECT RESPONSES
# ============================================

def get_response(question, reverse=False):
    print(f"\n{question}")
    for i, opt in enumerate(options):
        print(f"  {i+1}. {opt}")
    
    while True:
        try:
            choice = int(input("Enter your choice (1-5): "))
            if 1 <= choice <= 5:
                selected = options[choice-1]
                if reverse:
                    return score_map_reverse[selected]
                else:
                    return score_map_normal[selected]
            else:
                print("Please enter a number between 1 and 5.")
        except ValueError:
            print("Invalid input. Please enter a number.")

# ============================================
# RUN SURVEY
# ============================================

print("\n" + "="*60)
print("AUTISM SCREENING QUESTIONNAIRE")
print("(Based on key questions A8, A9, A10)")
print("="*60)

print("\n📌 Section 1: Behavioral Patterns & Interests")
section1_scores = []
for q in questions_section1:
    score = get_response(q, reverse=False)
    section1_scores.append(score)

print("\n📌 Section 2: Understanding Others' Emotions & Expressions")
section2_scores = []
for q in questions_section2:
    score = get_response(q, reverse=True)
    section2_scores.append(score)

print("\n📌 Section 3: Understanding Intentions of Others")
section3_scores = []
for q in questions_section3:
    score = get_response(q, reverse=False)
    section3_scores.append(score)

# ============================================
# CALCULATE RESULTS
# ============================================

total_section1 = sum(section1_scores)
total_section2 = sum(section2_scores)
total_section3 = sum(section3_scores)
total_score = total_section1 + total_section2 + total_section3

max_score = 60

print("\n" + "="*60)
print("📊 RESULTS")
print("="*60)

print(f"\nSection 1 Score (Behavioral Patterns): {total_section1}/20")
print(f"Section 2 Score (Emotion Understanding): {total_section2}/20")
print(f"Section 3 Score (Intentions Understanding): {total_section3}/20")
print(f"\n🔹 TOTAL SCORE: {total_score}/60")

# ============================================
# INTERPRETATION
# ============================================

print("\n" + "="*60)
print("🧾 INTERPRETATION")
print("="*60)

if total_score <= 20:
    risk = "Low"
    recommendation = "No significant symptoms detected. However, if you have concerns, consult a healthcare professional."
elif total_score <= 35:
    risk = "Moderate"
    recommendation = "Some mild signs may be present. It's advisable to consult a psychologist or psychiatrist."
elif total_score <= 50:
    risk = "High"
    recommendation = "Likely presence of noticeable autism-related traits. A comprehensive clinical evaluation is recommended."
else:
    risk = "Very High"
    recommendation = "Strong and clear indicators. Seek a full diagnostic assessment with a specialist as soon as possible."

print(f"\nRisk Level: {risk}")
print(f"Recommendation: {recommendation}")

print("\n" + "="*60)
print("⚠️ IMPORTANT NOTE:")
print("This questionnaire is a screening tool only and does not replace a clinical diagnosis.")
print("For a definitive diagnosis, consult a licensed psychiatrist or clinical psychologist.")
print("="*60)