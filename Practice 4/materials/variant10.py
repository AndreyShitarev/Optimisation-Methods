budget = 8
income_1 = {1: 10, 2: 16, 3: 21, 4: 24, 5: 26, 6: 27}
income_2 = {1: 9, 2: 15, 3: 20, 4: 23, 5: 25, 6: 26}
income_3 = {2: 6, 3: 11, 4: 15, 5: 18, 6: 20}

best_2 = {}
choices_2 = {}

for remaining in range(3, budget):
    totals = {}
    for x2 in range(1, remaining - 1):
        x3 = remaining - x2
        totals[x2] = income_2[x2] + income_3[x3]

    best_2[remaining] = max(totals.values())
    choices_2[remaining] = [
        x2 for x2, total in totals.items() if total == best_2[remaining]
    ]

totals_1 = {}
for x1 in range(1, budget - 2):
    totals_1[x1] = income_1[x1] + best_2[budget - x1]

best_income = max(totals_1.values())
plans = []
for x1, total in totals_1.items():
    if total == best_income:
        remaining = budget - x1
        for x2 in choices_2[remaining]:
            plans.append((x1, x2, remaining - x2))

print("Максимальный доход:", best_income)
print("Оптимальные планы:", plans)
