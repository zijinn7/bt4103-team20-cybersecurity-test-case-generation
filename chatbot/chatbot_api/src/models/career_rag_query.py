from pydantic import BaseModel


class CareerQueryInput(BaseModel):
    text: str


class CareerQueryOutput(BaseModel):
    input: str
    output: str
    intermediate_steps: list[str]