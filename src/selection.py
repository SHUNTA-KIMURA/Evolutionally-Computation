def tournament(population,rng,size):
    return min((rng.choice(population) for _ in range(size)),key=lambda x:x['learned_energy'])
