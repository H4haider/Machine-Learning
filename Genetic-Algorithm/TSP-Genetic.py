import random

CITIES = [
    "MM Alam Rd (HQ)",   # 0 — start/end point
    "Johar Town",         # 1
    "Shahdara",           # 2
    "DHA Phase 6",        # 3
    "Wapda Town",         # 4
    "Askari 10",          # 5
    "Allama Iqbal Town",  # 6
    "Mall Road",          # 7
]

DIST = [
    [0,  12, 22, 18, 14, 20,  8,  6],
    [12,  0, 30, 15,  8, 18, 10, 14],
    [22, 30,  0, 35, 28, 32, 20, 18],
    [18, 15, 35,  0, 12, 10, 22, 20],
    [14,  8, 28, 12,  0, 14, 12, 16],
    [20, 18, 32, 10, 14,  0, 18, 22],
    [ 8, 10, 20, 22, 12, 18,  0,  8],
    [ 6, 14, 18, 20, 16, 22,  8,  0],
]

def route_distance(route):
    dist = DIST[0][route[0]]
    for i in range(len(route) - 1):
        dist += DIST[route[i]][route[i + 1]]
    dist += DIST[route[-1]][0]
    return dist

def fitness(route):
    return 1 / route_distance(route)

def generate_route():
    route = list(range(1, len(CITIES)))
    random.shuffle(route)
    return route

def crossover_ox(parent1, parent2):
    n   = len(parent1)
    s, e = sorted(random.sample(range(n), 2))
    segment = parent1[s:e]
    child   = segment[:]
    for city in parent2:
        if city not in child:
            child.append(city)
    child = child[n - s:] + child[:n - s]
    return child

def mutate_swap(route):
    i, j = random.sample(range(len(route)), 2)
    route[i], route[j] = route[j], route[i]
    return route

def roulette_select(population, fit_values):
    total = sum(fit_values)
    probs = [f / total for f in fit_values]
    return random.choices(population, weights=probs, k=2)

POP_SIZE      = 20
NUM_GENS      = 100
MUTATION_RATE = 0.2

population = [generate_route() for _ in range(POP_SIZE)]

print("=" * 60)
print(f"{'Travelling Salesman Problem — Genetic Algorithm':^60}")
print("=" * 60)

best_ever_dist  = float('inf')
best_ever_route = None

for gen in range(1, NUM_GENS + 1):

    fit_values = [fitness(r) for r in population]
    distances  = [route_distance(r) for r in population]

    # Track best overall
    min_dist = min(distances)
    if min_dist < best_ever_dist:
        best_ever_dist  = min_dist
        best_ever_route = population[distances.index(min_dist)][:]

    print(f"Generation {gen:>3}  |  Best distance = {min_dist} km")

    new_pop = [best_ever_route[:]]   

    while len(new_pop) < POP_SIZE:
        p1, p2 = roulette_select(population, fit_values)
        child  = crossover_ox(p1, p2)

        if random.random() < MUTATION_RATE:
            child = mutate_swap(child)

        new_pop.append(child)

    population = new_pop

route_names = " → ".join(CITIES[i] for i in best_ever_route)
print(f"\n{'=' * 60}")
print(f"Best Route  : {CITIES[0]} → {route_names} → {CITIES[0]}")
print(f"Total Distance : {best_ever_dist} km")
