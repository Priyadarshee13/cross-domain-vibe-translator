from pydantic import BaseModel, ConfigDict, Field, field_validator


class MovieMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    overview: str = Field(default="", max_length=10000)
    genres: list[str] = Field(default_factory=list, max_length=20)
    keywords: list[str] = Field(default_factory=list, max_length=50)
    tagline: str = Field(default="", max_length=500)
    audience_reviews: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Movie title cannot be empty.")

        return value

    @field_validator("overview", "tagline")
    @classmethod
    def clean_text(cls, value):
        return value.strip()

    @field_validator("genres", "keywords", "audience_reviews")
    @classmethod
    def clean_lists(cls, values):
        return [
            value.strip()
            for value in values
            if isinstance(value, str) and value.strip()
        ]