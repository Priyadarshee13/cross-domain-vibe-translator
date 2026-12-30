import os

import httpx
from dotenv import load_dotenv

from app.models.movie import MovieMetadata


load_dotenv()


class TMDBServiceError(Exception):
    pass


class TMDBService:

    def __init__(self):
        self.access_token = os.getenv("TMDB_ACCESS_TOKEN")
        self.base_url = os.getenv(
            "TMDB_BASE_URL",
            "https://api.themoviedb.org/3"
        )

        if not self.access_token:
            raise ValueError("TMDB_ACCESS_TOKEN is missing from .env")

        self.headers = {
            "Authorization": f"Bearer {self.access_token}",
            "accept": "application/json",
        }

    def _get(self, endpoint, params=None):
        try:
            response = httpx.get(
                f"{self.base_url}{endpoint}",
                headers=self.headers,
                params=params,
                timeout=20.0,
            )
            response.raise_for_status()
            return response.json()

        except httpx.HTTPStatusError as exc:
            raise TMDBServiceError(
                f"TMDB API returned status {exc.response.status_code}"
            ) from exc

        except httpx.RequestError as exc:
            raise TMDBServiceError(
                "Unable to connect to TMDB."
            ) from exc

    def search_movie(self, title: str, year: int | None = None):
        title = title.strip()

        if not title:
            raise ValueError("Movie title cannot be empty.")

        params = {"query": title}

        if year is not None:
            params["year"] = year

        data = self._get("/search/movie", params)

        return data.get("results", [])

    def get_movie_metadata(self, movie_id: int) -> MovieMetadata:
        details = self._get(
            f"/movie/{movie_id}",
            {"append_to_response": "keywords,reviews"},
        )

        genres = [
            genre["name"]
            for genre in details.get("genres", [])
        ]

        keyword_data = details.get("keywords", {})
        keywords = [
            keyword["name"]
            for keyword in keyword_data.get("keywords", [])
        ]

        reviews = [
            review["content"]
            for review in details.get("reviews", {}).get("results", [])
            if review.get("content")
        ][:20]

        return MovieMetadata(
            title=details.get("title", ""),
            overview=details.get("overview", ""),
            genres=genres,
            keywords=keywords,
            tagline=details.get("tagline", ""),
            audience_reviews=reviews,
        )

    def get_movie_by_title(
        self,
        title: str,
        year: int | None = None
    ) -> MovieMetadata:

        results = self.search_movie(title, year)

        if not results:
            raise TMDBServiceError(
                f"No movie found for title: {title}"
            )

        movie_id = results[0]["id"]

        return self.get_movie_metadata(movie_id)