import random

def fitness_function(x):
    return (-x**2) / 10 + 3 * x

def generate_chromosome():
    return [random.randint(0, 1) for _ in range(5)]

def decode_chromosome(chromosome):
    x = 0
    for bit in chromosome:
        x = (x << 1) | bit
    return x

def crossover(c1, c2):
    point = random.randint(1, len(c1) - 1)
    child1 = c1[:point] + c2[point:]
    child2 = c2[:point] + c1[point:]
    return child1, child2

def mutate(chromosome):
    point = random.randint(0, len(chromosome) - 1)
    chromosome[point] = 1 - chromosome[point]
    return chromosome

def roulette_select(population, fitness_values):
    total = sum(fitness_values)
    probs = [f / total for f in fitness_values]
    selected_indices = random.choices(range(len(population)), weights=probs, k=len(population))
    return [population[i] for i in selected_indices]

population_size = 10
population = [generate_chromosome() for _ in range(population_size)]

THEORETICAL_MAX = 22.5   
TARGET          = 0.9 * THEORETICAL_MAX   # 90% threshold = 20.25

print("=" * 55)
print(f"{'Initial Population':^55}")
print("=" * 55)
print(f"{'#':<4} {'Chromosome':<12} {'x':>4} {'f(x)':>8} {'Sel. Prob':>10}")
print("-" * 55)

fit_init  = [fitness_function(decode_chromosome(c)) for c in population]
total_fit = sum(fit_init)
for i, (c, f) in enumerate(zip(population, fit_init)):
    x    = decode_chromosome(c)
    prob = f / total_fit
    print(f"{i+1:<4} {''.join(map(str,c)):<12} {x:>4} {f:>8.2f} {prob:>9.4f}")

# ─── Main GA loop ────────────────────────────────────────────────────
generation = 0

while True:
    generation += 1

    x_values      = [decode_chromosome(c) for c in population]
    fitness_values = [fitness_function(x) for x in x_values]

    best_fitness = max(fitness_values)
    if best_fitness >= TARGET:
        print(f"\n{'=' * 55}")
        print(f"Termination condition met at generation {generation}!")
        break

    selected = roulette_select(population, fitness_values)

    new_population = []
    for i in range(0, population_size, 2):
        p1 = selected[i]
        p2 = selected[i + 1] if i + 1 < population_size else selected[0]
        c1, c2 = crossover(p1, p2)

        if generation % 3 == 0:    
            c1 = mutate(c1)
            c2 = mutate(c2)

        new_population.extend([c1, c2])

    population = new_population[:population_size]

    fit_vals = [fitness_function(decode_chromosome(c)) for c in population]
    total    = sum(fit_vals)
    print(f"\n{'Generation ' + str(generation):^55}")
    print("-" * 55)
    print(f"{'#':<4} {'Chromosome':<12} {'x':>4} {'f(x)':>8} {'Sel. Prob':>10}")
    print("-" * 55)
    for i, (c, f) in enumerate(zip(population, fit_vals)):
        x    = decode_chromosome(c)
        prob = f / total if total > 0 else 0
        print(f"{i+1:<4} {''.join(map(str,c)):<12} {x:>4} {f:>8.2f} {prob:>9.4f}")

final_fit  = [fitness_function(decode_chromosome(c)) for c in population]
best_idx   = final_fit.index(max(final_fit))
best_chr   = population[best_idx]
best_x     = decode_chromosome(best_chr)
best_f     = final_fit[best_idx]

print(f"\nBest Chromosome : {''.join(map(str, best_chr))}")
print(f"Best x          : {best_x}")
print(f"Best f(x)       : {best_f:.2f}")
