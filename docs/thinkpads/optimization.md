# Optimization
Refers to running permutations on ranges of possible indicators values and returning the best values with the highest winrates.

```mermaid
classDiagram
    StrategyOptimizer o--> SignalCreator
    StrategyOptimizer o--> CombinationGenerator

    class StrategyOptimizer<<interface>>{
        - signal_creator: SignalCreator
        - combination_generator: CombinationGenerator

        + ParameterOptimizerV2(SignalCreator, CombinationGenerator) None
        + make_entry(**kwargs) tuple[float, float, float]*
        + optimize_strategy() None*
    }

    class SignalCreator<<interface>>{
        - __candles_repo: CandlesRepo

        + SignalCreator(candles_repo: CandlesRepo, **kwargs) None
    }

    class CombinationGenerator{
        + generate_combination(dict) None
    }
```

