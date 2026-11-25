The purpose is to return a dataframe containing three columns:
1. Time
2. Long signals
3. Short signals

```mermaid
classDiagram
    Client --> SignalCreator : Input dataset
    SignalCreator <|-- SMACrossOver_V0 : Extends
    
    class Client
    class SignalCreator <<interface>>{
        + make_signals(candles: pd.DataFrame) : pd.DataFrame*
    }
    class SMACrossOver_V0{
        + make_signals(candles: pd.DataFrame) : pd.DataFrame
    }
```
