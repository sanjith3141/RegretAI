import pandas as pd
import numpy as np

np.random.seed(42)

n = 15000
target_regret_1 = int(0.35 * n)
target_regret_0 = n - target_regret_1

rows = []

categories = ['electronics','clothing','grocery','luxury','education','subscriptions']

def generate_row():
    price = np.random.randint(50, 200000)
    income = np.random.randint(10000, 300000)
    savings = np.random.randint(0, 1000000)
    category = np.random.choice(categories)
    discount = np.random.randint(0, 80)
    urgency = np.random.randint(1, 4)
    brand = np.random.randint(1, 6)
    peer = np.random.randint(1, 11)
    mood = np.random.randint(0, 3)
    impulsiveness = np.random.randint(1, 11)

    # 🔥 NEW: research scale
    research = np.random.randint(1, 11)

    score = 0
    ratio = price / income

    # price-income logic
    if ratio < 0.01:
        score += 0
    elif ratio < 0.3:
        score += 0.3
    elif ratio < 0.5:
        score += 0.6
    else:
        score += 0.9

    # savings logic
    if price > savings:
        score += 0.9
    elif price > 0.5 * savings:
        score += 0.5

    # 🔥 UPDATED logic
    if impulsiveness > 7 and research < 4:
        score += 0.7

    # mood
    if mood == 0:
        score += 0.3
    elif mood == 2:
        score += 0.1

    # urgency
    if urgency == 3:
        score += 0.3

    # peer
    if peer > 7 and ratio > 0.3:
        score += 0.4

    # discount illusion
    if discount > 40 and impulsiveness > 6:
        score += 0.4

    # category
    if category == 'electronics':
        score += 0.3
    elif category == 'luxury':
        score += 0.5
    elif category == 'grocery':
        score -= 0.5

    # brand buffer
    if brand > 4:
        score -= 0.2

    # overrides
    if ratio < 0.005:
        score = 0
    if price > income:
        score = 1
    if price > savings and impulsiveness > 7:
        score = 1

    regret = 1 if score > 0.6 else 0

    return [price, income, savings, category, discount, urgency,
            brand, peer, mood, impulsiveness, research, regret]

count_0 = 0
count_1 = 0

while count_0 < target_regret_0 or count_1 < target_regret_1:
    row = generate_row()
    if row[-1] == 0 and count_0 < target_regret_0:
        rows.append(row)
        count_0 += 1
    elif row[-1] == 1 and count_1 < target_regret_1:
        rows.append(row)
        count_1 += 1

df = pd.DataFrame(rows, columns=[
    'price','income','savings','category','discount','urgency',
    'brand','peer_influence','mood','impulsiveness','research','regret'
])

df.to_excel("regret_dataset.xlsx", index=False)

print("✅ New dataset generated!")
