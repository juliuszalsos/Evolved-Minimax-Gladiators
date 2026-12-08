"""Genetic algorithm that balances the archetypes through AI-vs-AI games.

    python -m ga run                 full run (default 60 minutes)
    python -m ga run --quick         ~3-minute smoke test of the whole pipeline
    python -m ga report runs/<run>   rebuild summary.md and charts
    python -m ga install runs/<run>  copy the run's stats into data/archetypes.json
"""