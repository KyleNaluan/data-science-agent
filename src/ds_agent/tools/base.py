from abc import ABC, abstractmethod

import pandas as pd


class Tool(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    @abstractmethod
    def input_schema(self) -> dict: ...

    @abstractmethod
    def run(self, df: pd.DataFrame, **kwargs) -> dict:
        """Execute tool on a DataFrame.

        MUST return aggregate-only data (column-level stats, counts, schema).
        Must never include a row that ties multiple field values together.
        See ADR-0002.
        """
        ...

    def to_llm_dict(self, output: dict) -> dict:
        """Project a run() result down to what the LLM can reason about.

        run() returns everything the chart renderer and the report need, which
        for some tools includes bulk arrays — histogram bin counts and edges,
        outlier row indices, the full NxN correlation matrix. The model cannot
        reason about those, but they dominate the request payload: measured on
        a 5,000-row, 15-column CSV they are 72% of the tokens sent.

        The graph stores run()'s full output for rendering and sends this
        projection to the model, so tools that carry such arrays override this
        to drop them. The default is the identity projection.
        """
        return output

    def to_anthropic_def(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
