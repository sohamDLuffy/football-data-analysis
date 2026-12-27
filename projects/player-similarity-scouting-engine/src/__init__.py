"""Player Similarity & Scouting Engine.

Pipeline: official FPL API -> per-90 features -> position percentiles ->
StandardScaler -> PCA + KMeans archetypes -> cosine-similarity neighbours.
"""
