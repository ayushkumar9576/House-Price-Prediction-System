"""
STRATEGIES:
    1. DropMissingValuesStrategy   — Drops rows or columns that have too many NaNs.
    2. FillMissingValuesStrategy   — Fills NaNs using: mean, median, mode, or a constant value.
"""
from __future__ import annotations
import logging
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

class MissingValueHandlingStrategy(ABC):
    @abstractmethod
    def handle(self,df: pd.DataFrame)-> pd.DataFrame:
        pass


class DropMissingValuesStrategy(MissingValueHandlingStrategy):
    def __init__(self, axis: int = 0, thresh: int|None = None)-> None:
        self.axis = axis
        self.thresh = thresh
    
    def handle(self, df: pd.DataFrame)->pd.DataFrame:
        logger.info(f"Dropping missing value with axis = {self.axis} and thresh = {self.thresh}")
        
        kwargs = {"axis": self.axis}
        if self.thresh is not None:
            kwargs["thresh"] = self.thresh

        cleaned = df.dropna(**kwargs)
        
        logger.info("Dropped Missing values")
        return cleaned
    

class FillMissingValueStrategy(MissingValueHandlingStrategy):
    def __init__(self, method: str = "mean", fill_value: Any = None)-> None:
        self.method = method
        self.fill_value = fill_value
    
    def handle(self, df: pd.DataFrame)->pd.DataFrame:
        logger.info(f"Filling missing Values Using method {self.method}")

        cleaned = df.copy()
        
        if self.method=="mean":
            numeric_col = cleaned.select_dtypes(include="number").columns
            cleaned[numeric_col] = cleaned[numeric_col].fillna(df[numeric_col].mean())
        elif self.method=="median":
            numeric_col = cleaned.select_dtypes(include="number").columns
            cleaned[numeric_col] = cleaned[numeric_col].fillna(df[numeric_col].median())
        elif self.method=="mode":
            for c in cleaned.columns:
                mode_series = df[c].mode()
                if not mode_series.empty:
                    cleaned[c] = cleaned[c].fillna(mode_series.iloc[0])
        elif self.method=="constant":
            if self.fill_value is None:
                raise ValueError("fill_value must be provided when method='constant'")
            cleaned = cleaned.fillna(self.fill_value)
        else:
            raise ValueError(f"Unsupported method: {self.method}")

        logger.info("Missing values Handled")
        return cleaned


class MissingValueHandler:
    def __init__(self, strategy: MissingValueHandlingStrategy)->None:
        self._strategy = strategy

    def set_strategy(self, strategy: MissingValueHandlingStrategy)->None:
        logger.info("Changing the Handling method.")
        
        self._strategy = strategy
    
    def handle_missing_value(self, df: pd.DataFrame)->pd.DataFrame:
        logger.info("Executing missing value handling strategy")
        
        return self._strategy.handle(df)