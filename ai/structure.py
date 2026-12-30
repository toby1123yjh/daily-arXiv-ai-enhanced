from typing import List
from pydantic import BaseModel, Field, field_validator
from runtime import build_topics_field_description, normalize_llm_topics


class Structure(BaseModel):
    tldr: str = Field(description="用一句话讲清论文最值得注意的发现或想法。")
    motivation: str = Field(description="研究者想解决什么问题？具体难在哪里？")
    method: str = Field(description="作者怎么研究这个问题？抓住关键做法或实验对比。")
    result: str = Field(description="用最有说服力的证据说明结果。引用数字时交代它在什么条件下衡量了什么。")
    conclusion: str = Field(description="据此，作者能得出什么结论？保留摘要中提到的局限或取舍，不引申建议。")
    topics: List[str] = Field(
        default_factory=list,
        description=build_topics_field_description(),
    )

    @field_validator("topics", mode="before")
    @classmethod
    def _validate_topics(cls, value):
        return normalize_llm_topics(value)
