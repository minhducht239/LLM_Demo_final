from pydantic import BaseModel, Field

class PolicyClauseExtraction(BaseModel):
    clauseTitle: str
    clauseText: str
    stakeHolder: list[str] = []
    regulations: list[str] = []
