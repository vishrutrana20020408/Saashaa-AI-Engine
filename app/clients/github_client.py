# ai-engine/app/clients/github_client.py

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from app.core.config import settings


class GitHubClient:
    """
    Lightweight GitHub API client for the AI Engine.

    Responsibilities:
    - fetch repository metadata
    - fetch README content
    - fetch languages
    - fetch topics
    - fetch selected repository file listings
    - normalize GitHub URLs into owner/repo form
    - fail safely so service-layer heuristics can continue without hard crashes

    Design goals:
    - keep GitHub API access centralized
    - remain usable even when no token is configured
    - return clean Python dictionaries/lists to service layer
    - avoid leaking raw HTTP/requests details into services
    """

    USER_AGENT = "ai-engine-github-client/1.0"

    def __init__(self) -> None:
        self.base_url = settings.GITHUB_API_BASE_URL.rstrip("/")
        self.timeout = settings.GITHUB_TIMEOUT_SECONDS
        self.token = settings.GITHUB_TOKEN

    # ------------------------------------------------------------------
    # Public availability / diagnostics
    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        """
        Client is always structurally available, though some requests may be
        rate-limited without a token.
        """
        return True

    def is_authenticated(self) -> bool:
        """
        Whether a GitHub token is configured.
        """
        return bool(self.token)

    def client_info(self) -> Dict[str, Any]:
        return {
            "base_url": self.base_url,
            "timeout_seconds": self.timeout,
            "authenticated": self.is_authenticated(),
        }

    # ------------------------------------------------------------------
    # URL / repository parsing
    # ------------------------------------------------------------------
    def parse_repository_url(self, repository_url: str) -> Tuple[str, str]:
        """
        Parse a GitHub repository URL into (owner, repo).

        Supported examples:
        - https://github.com/owner/repo
        - http://github.com/owner/repo
        - github.com/owner/repo
        - owner/repo

        Raises:
            ValueError if the repository identifier is invalid.
        """
        raw = (repository_url or "").strip()
        if not raw:
            raise ValueError("repository_url is required.")

        # direct owner/repo shorthand
        if re.fullmatch(r"[\w.-]+/[\w.-]+", raw):
            owner, repo = raw.split("/", 1)
            return owner.strip(), self._strip_git_suffix(repo.strip())

        normalized = raw
        if "://" not in normalized:
            normalized = f"https://{normalized}"

        parsed = urlparse(normalized)
        host = (parsed.netloc or "").lower()
        path = (parsed.path or "").strip("/")

        if "github.com" not in host:
            raise ValueError("Only github.com repository URLs are supported.")

        parts = [part for part in path.split("/") if part]
        if len(parts) < 2:
            raise ValueError("Repository URL must include owner and repository name.")

        owner = parts[0].strip()
        repo = self._strip_git_suffix(parts[1].strip())

        if not owner or not repo:
            raise ValueError("Could not extract owner/repo from GitHub URL.")

        return owner, repo

    def build_repository_api_url(self, owner: str, repo: str) -> str:
        return f"{self.base_url}/repos/{owner}/{repo}"

    # ------------------------------------------------------------------
    # High-level repository fetch helpers
    # ------------------------------------------------------------------
    def fetch_repository_bundle(
        self,
        *,
        repository_url: Optional[str] = None,
        owner: Optional[str] = None,
        repo: Optional[str] = None,
        include_readme: bool = True,
        include_languages: bool = True,
        include_topics: bool = True,
    ) -> Dict[str, Any]:
        """
        Fetch a combined repository bundle useful for analysis services.

        Returns:
        {
            "repository": {...} | {},
            "readme_text": "...",
            "languages": [...],
            "topics": [...],
            "errors": [...]
        }
        """
        final_owner, final_repo = self._resolve_owner_repo(
            repository_url=repository_url,
            owner=owner,
            repo=repo,
        )

        errors: List[str] = []

        repository: Dict[str, Any] = {}
        readme_text = ""
        languages: List[str] = []
        topics: List[str] = []

        try:
            repository = self.get_repository(owner=final_owner, repo=final_repo)
        except Exception as exc:
            errors.append(f"repository: {exc}")

        if include_readme:
            try:
                readme_text = self.get_readme_text(owner=final_owner, repo=final_repo)
            except Exception as exc:
                errors.append(f"readme: {exc}")

        if include_languages:
            try:
                languages = self.get_languages(owner=final_owner, repo=final_repo)
            except Exception as exc:
                errors.append(f"languages: {exc}")

        if include_topics:
            try:
                topics = self.get_topics(owner=final_owner, repo=final_repo)
            except Exception as exc:
                errors.append(f"topics: {exc}")

        return {
            "repository": repository,
            "readme_text": readme_text,
            "languages": languages,
            "topics": topics,
            "errors": errors,
        }

    def get_repository(self, *, owner: str, repo: str) -> Dict[str, Any]:
        """
        Fetch repository metadata from GitHub.
        """
        url = self.build_repository_api_url(owner, repo)
        data = self._get_json(url)

        return {
            "id": data.get("id"),
            "name": data.get("name") or repo,
            "full_name": data.get("full_name") or f"{owner}/{repo}",
            "description": data.get("description") or "",
            "html_url": data.get("html_url") or f"https://github.com/{owner}/{repo}",
            "default_branch": data.get("default_branch") or "main",
            "private": bool(data.get("private", False)),
            "fork": bool(data.get("fork", False)),
            "archived": bool(data.get("archived", False)),
            "disabled": bool(data.get("disabled", False)),
            "stargazers_count": data.get("stargazers_count", 0),
            "watchers_count": data.get("watchers_count", 0),
            "forks_count": data.get("forks_count", 0),
            "open_issues_count": data.get("open_issues_count", 0),
            "size": data.get("size", 0),
            "language": data.get("language") or "",
            "topics": data.get("topics") or [],
            "homepage": data.get("homepage") or "",
            "created_at": data.get("created_at") or "",
            "updated_at": data.get("updated_at") or "",
            "pushed_at": data.get("pushed_at") or "",
            "license": (data.get("license") or {}).get("name", ""),
            "owner": {
                "login": ((data.get("owner") or {}).get("login") or owner),
                "html_url": ((data.get("owner") or {}).get("html_url") or f"https://github.com/{owner}"),
            },
        }

    def get_readme_text(self, *, owner: str, repo: str) -> str:
        """
        Fetch repository README as decoded UTF-8 text when possible.

        Strategy:
        - first use /readme endpoint
        - then decode base64 content if present
        - fallback to download_url if needed
        """
        url = f"{self.base_url}/repos/{owner}/{repo}/readme"
        data = self._get_json(
            url,
            headers={
                "Accept": "application/vnd.github+json",
            },
        )

        content = data.get("content")
        encoding = (data.get("encoding") or "").lower()
        download_url = data.get("download_url") or ""

        if content and encoding == "base64":
            try:
                import base64

                decoded = base64.b64decode(content, validate=False)
                return decoded.decode("utf-8", errors="replace").strip()
            except Exception:
                pass

        if download_url:
            return self._get_text(download_url).strip()

        return ""

    def get_languages(self, *, owner: str, repo: str) -> List[str]:
        """
        Fetch repository languages, ordered by byte count descending.
        """
        url = f"{self.base_url}/repos/{owner}/{repo}/languages"
        data = self._get_json(url)

        if not isinstance(data, dict):
            return []

        ordered = sorted(
            data.items(),
            key=lambda item: float(item[1] or 0),
            reverse=True,
        )
        return [str(language).strip() for language, _ in ordered if str(language).strip()]

    def get_topics(self, *, owner: str, repo: str) -> List[str]:
        """
        Fetch repository topics.
        """
        url = self.build_repository_api_url(owner, repo)
        data = self._get_json(
            url,
            headers={
                "Accept": "application/vnd.github+json",
            },
        )

        topics = data.get("topics") or []
        if not isinstance(topics, list):
            return []
        return [str(topic).strip() for topic in topics if str(topic).strip()]

    def list_root_contents(self, *, owner: str, repo: str, path: str = "") -> List[Dict[str, Any]]:
        """
        List repository contents for a path. Useful for quick file-signal inspection.
        """
        path_part = f"/{path.strip('/')}" if path and path.strip("/") else ""
        url = f"{self.base_url}/repos/{owner}/{repo}/contents{path_part}"
        data = self._get_json(url)

        if not isinstance(data, list):
            return []

        results: List[Dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            results.append(
                {
                    "name": item.get("name") or "",
                    "path": item.get("path") or "",
                    "type": item.get("type") or "",
                    "size": item.get("size", 0),
                    "download_url": item.get("download_url") or "",
                    "html_url": item.get("html_url") or "",
                }
            )
        return results

    def get_file_text(self, *, owner: str, repo: str, path: str) -> str:
        """
        Fetch a repository file by content API and decode text if possible.
        """
        if not path or not path.strip():
            raise ValueError("path is required.")

        url = f"{self.base_url}/repos/{owner}/{repo}/contents/{path.strip('/')}"
        data = self._get_json(url)

        content = data.get("content")
        encoding = (data.get("encoding") or "").lower()
        download_url = data.get("download_url") or ""

        if content and encoding == "base64":
            try:
                import base64

                decoded = base64.b64decode(content, validate=False)
                return decoded.decode("utf-8", errors="replace").strip()
            except Exception:
                pass

        if download_url:
            return self._get_text(download_url).strip()

        return ""

    def search_common_project_files(self, *, owner: str, repo: str) -> Dict[str, List[str]]:
        """
        Inspect repository root for common engineering-signal files.

        Returns categorized file hits.
        """
        contents = self.list_root_contents(owner=owner, repo=repo)
        names = {item["name"].lower(): item["name"] for item in contents}

        result = {
            "build_files": [],
            "test_files": [],
            "deployment_files": [],
            "config_files": [],
        }

        for lower_name, original_name in names.items():
            if lower_name in {
                "package.json",
                "requirements.txt",
                "pom.xml",
                "build.gradle",
                "settings.gradle",
                "pyproject.toml",
                "cargo.toml",
                "go.mod",
            }:
                result["build_files"].append(original_name)

            if lower_name in {
                "pytest.ini",
                "jest.config.js",
                "jest.config.ts",
                "cypress.config.js",
                "cypress.config.ts",
                "tox.ini",
            }:
                result["test_files"].append(original_name)

            if lower_name in {
                "dockerfile",
                "docker-compose.yml",
                "docker-compose.yaml",
                "jenkinsfile",
                "main.tf",
            }:
                result["deployment_files"].append(original_name)

            if lower_name in {
                ".env.example",
                ".gitignore",
                "tsconfig.json",
                "vite.config.ts",
                "vite.config.js",
                "next.config.js",
                "next.config.ts",
            }:
                result["config_files"].append(original_name)

        return result

    # ------------------------------------------------------------------
    # Low-level HTTP helpers
    # ------------------------------------------------------------------
    def _resolve_owner_repo(
        self,
        *,
        repository_url: Optional[str],
        owner: Optional[str],
        repo: Optional[str],
    ) -> Tuple[str, str]:
        if owner and repo:
            return owner.strip(), self._strip_git_suffix(repo.strip())

        if repository_url:
            return self.parse_repository_url(repository_url)

        raise ValueError("Either repository_url or both owner and repo must be provided.")

    def _default_headers(self) -> Dict[str, str]:
        headers = {
            "User-Agent": self.USER_AGENT,
            "Accept": "application/vnd.github+json",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _merge_headers(self, extra_headers: Optional[Dict[str, str]]) -> Dict[str, str]:
        headers = self._default_headers()
        if extra_headers:
            headers.update(extra_headers)
        return headers

    def _get_json(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        response = self._request("GET", url, headers=headers)
        try:
            data = response.json()
        except Exception as exc:
            raise RuntimeError(f"GitHub API returned non-JSON response for {url}.") from exc

        if isinstance(data, dict) and data.get("message") and response.status_code >= 400:
            raise RuntimeError(f"GitHub API error: {data.get('message')}")

        if not isinstance(data, dict) and not isinstance(data, list):
            raise RuntimeError("Unexpected GitHub API response shape.")

        return data  # type: ignore[return-value]

    def _get_text(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
    ) -> str:
        response = self._request("GET", url, headers=headers)
        return response.text

    def _request(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
    ) -> requests.Response:
        merged_headers = self._merge_headers(headers)

        try:
            response = requests.request(
                method=method.upper(),
                url=url,
                headers=merged_headers,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"GitHub request failed: {exc}") from exc

        if response.status_code == 404:
            raise RuntimeError("GitHub resource not found.")
        if response.status_code == 401:
            raise RuntimeError("GitHub authentication failed.")
        if response.status_code == 403:
            raise RuntimeError(
                "GitHub access forbidden or rate-limited. A token may be required."
            )
        if response.status_code >= 400:
            body_preview = response.text[:300].strip()
            raise RuntimeError(
                f"GitHub request failed with status {response.status_code}: {body_preview}"
            )

        return response

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _strip_git_suffix(value: str) -> str:
        if value.lower().endswith(".git"):
            return value[:-4]
        return value