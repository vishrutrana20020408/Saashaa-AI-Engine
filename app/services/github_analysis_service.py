# ai-engine/app/services/github_analysis_service.py

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.core.config import settings
from app.core.constants import (
    KNOWN_CLOUD_TOOLS,
    KNOWN_DATABASES,
    KNOWN_DEV_TOOLS,
    KNOWN_FRAMEWORKS,
    KNOWN_LANGUAGES,
    MAX_README_CHARS,
    README_EXPECTED_SECTIONS,
    STOPWORDS_MINI,
    deduplicate_preserve_order,
    normalize_skill_name,
)
from app.core.prompts import format_prompt

try:
    from app.clients.llm_client import LLMClient
except Exception:  # pragma: no cover
    LLMClient = None  # type: ignore


class GitHubAnalysisService:
    """
    GitHub repository analysis service.

    Responsibilities:
    - analyze repository README + metadata
    - detect tech stack and engineering signals
    - extract skills for resume/interview workflows
    - generate truthful resume bullets from repository evidence
    - optionally enhance outputs with an LLM while preserving deterministic fallback logic
    """

    WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]*")
    HEADING_PATTERN = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$", re.MULTILINE)
    BULLET_PATTERN = re.compile(r"^\s*[-*•‣▪◦]\s+", re.MULTILINE)
    URL_PATTERN = re.compile(r"https?://[^\s)]+", re.IGNORECASE)
    FILE_NAME_PATTERN = re.compile(
        r"\b(dockerfile|docker-compose|package\.json|requirements\.txt|pom\.xml|build\.gradle|settings\.gradle|vite\.config|next\.config|tsconfig\.json|terraform|main\.tf|jenkinsfile|github actions|workflow|pytest|jest|cypress)\b",
        re.IGNORECASE,
    )

    ENGINEERING_SIGNAL_PATTERNS: Dict[str, Tuple[str, ...]] = {
        "architecture": (
            "architecture",
            "microservices",
            "modular",
            "layered",
            "service layer",
            "controller",
            "api design",
            "system design",
            "clean architecture",
        ),
        "testing": (
            "test",
            "tests",
            "pytest",
            "jest",
            "cypress",
            "unit testing",
            "integration testing",
            "coverage",
        ),
        "documentation": (
            "installation",
            "usage",
            "setup",
            "readme",
            "documentation",
            "api docs",
            "examples",
        ),
        "deployment": (
            "deployment",
            "docker",
            "kubernetes",
            "terraform",
            "ci/cd",
            "github actions",
            "jenkins",
            "hosted",
        ),
        "security": (
            "authentication",
            "authorization",
            "jwt",
            "oauth",
            "security",
            "encryption",
            "rbac",
        ),
        "maintainability": (
            "lint",
            "format",
            "type safety",
            "typescript",
            "validation",
            "clean code",
            "refactor",
            "modular",
        ),
    }

    RISK_PATTERNS: Dict[str, Tuple[str, ...]] = {
        "missing_tests": ("todo", "coming soon", "future work"),
        "weak_documentation": ("wip", "under construction", "in progress"),
        "deployment_gap": ("run locally", "localhost"),
    }

    def __init__(self) -> None:
        self.llm_client = self._build_llm_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze_repository(self, request: Any) -> Any:
        """
        Main repository analysis entrypoint.
        """
        payload = self._extract_request_payload(request)

        repository_url = self._safe_str(
            payload.get("repository_url") or payload.get("repo_url") or payload.get("url")
        )
        repository_name = self._safe_str(
            payload.get("repository_name") or payload.get("repo_name") or payload.get("name")
        )
        description = self._safe_str(payload.get("description"))
        readme_text = self._prepare_readme_text(
            payload.get("readme_text") or payload.get("readme") or ""
        )
        languages = self._normalize_string_list(payload.get("languages"))
        topics = self._normalize_string_list(payload.get("topics"))
        metadata = self._normalize_metadata(payload.get("metadata"))

        analysis = self._heuristic_repository_analysis(
            repository_url=repository_url,
            repository_name=repository_name,
            description=description,
            readme_text=readme_text,
            languages=languages,
            topics=topics,
            metadata=metadata,
        )

        llm_result = self._try_llm_repository_analysis(
            repository_url=repository_url,
            repository_name=repository_name,
            description=description,
            readme_text=readme_text,
            languages=languages,
            topics=topics,
            metadata=metadata,
        )
        if llm_result:
            analysis = self._merge_repository_analysis(analysis, llm_result)

        return {
            "success": True,
            "message": "GitHub repository analyzed successfully.",
            "project_name": analysis["project_name"],
            "repository_url": analysis["repository_url"],
            "summary": analysis["summary"],
            "tech_stack": analysis["tech_stack"],
            "strengths": analysis["strengths"],
            "weaknesses": analysis["weaknesses"],
            "risks": analysis["risks"],
            "engineering_signals": analysis["engineering_signals"],
            "resume_bullets": analysis["resume_bullets"],
            "suggestions": analysis["suggestions"],
        }

    def extract_skills(self, request: Any) -> Any:
        """
        Extract structured skills from repository inputs.
        """
        payload = self._extract_request_payload(request)

        repository_name = self._safe_str(
            payload.get("repository_name") or payload.get("repo_name") or payload.get("name")
        )
        description = self._safe_str(payload.get("description"))
        readme_text = self._prepare_readme_text(
            payload.get("readme_text") or payload.get("readme") or ""
        )
        languages = self._normalize_string_list(payload.get("languages"))
        topics = self._normalize_string_list(payload.get("topics"))
        metadata = self._normalize_metadata(payload.get("metadata"))

        extracted = self._heuristic_skill_extraction(
            repository_name=repository_name,
            description=description,
            readme_text=readme_text,
            languages=languages,
            topics=topics,
            metadata=metadata,
        )

        llm_result = self._try_llm_skill_extraction(
            repository_name=repository_name,
            description=description,
            readme_text=readme_text,
            languages=languages,
            topics=topics,
            metadata=metadata,
        )
        if llm_result:
            extracted = self._merge_skill_extraction(extracted, llm_result)

        return {
            "success": True,
            "message": "GitHub skills extracted successfully.",
            "languages": extracted["languages"],
            "frameworks": extracted["frameworks"],
            "tools": extracted["tools"],
            "platforms": extracted["platforms"],
            "databases": extracted["databases"],
            "cloud": extracted["cloud"],
            "concepts": extracted["concepts"],
            "confidence_notes": extracted["confidence_notes"],
        }

    def analyze_readme(self, request: Any) -> Any:
        """
        README-focused analysis.
        """
        payload = self._extract_request_payload(request)

        repository_name = self._safe_str(
            payload.get("repository_name") or payload.get("repo_name") or payload.get("name")
        )
        readme_text = self._prepare_readme_text(
            payload.get("readme_text") or payload.get("readme") or ""
        )

        analysis = self._heuristic_readme_analysis(
            repository_name=repository_name,
            readme_text=readme_text,
        )

        llm_result = self._try_llm_readme_analysis(
            repository_name=repository_name,
            readme_text=readme_text,
        )
        if llm_result:
            analysis = self._merge_readme_analysis(analysis, llm_result)

        return {
            "success": True,
            "message": "GitHub README analyzed successfully.",
            "project_summary": analysis["project_summary"],
            "documentation_quality": analysis["documentation_quality"],
            "detected_stack": analysis["detected_stack"],
            "missing_sections": analysis["missing_sections"],
            "strengths": analysis["strengths"],
            "suggestions": analysis["suggestions"],
        }

    # ------------------------------------------------------------------
    # Core heuristic analysis
    # ------------------------------------------------------------------
    def _heuristic_repository_analysis(
        self,
        *,
        repository_url: str,
        repository_name: str,
        description: str,
        readme_text: str,
        languages: List[str],
        topics: List[str],
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        tech_stack = self._detect_tech_stack(
            repository_name=repository_name,
            description=description,
            readme_text=readme_text,
            languages=languages,
            topics=topics,
            metadata=metadata,
        )
        engineering_signals = self._detect_engineering_signals(
            readme_text=readme_text,
            metadata=metadata,
            tech_stack=tech_stack,
        )
        strengths = self._build_repository_strengths(
            repository_name=repository_name,
            description=description,
            readme_text=readme_text,
            tech_stack=tech_stack,
            engineering_signals=engineering_signals,
            metadata=metadata,
        )
        weaknesses = self._build_repository_weaknesses(
            readme_text=readme_text,
            engineering_signals=engineering_signals,
            metadata=metadata,
        )
        risks = self._build_repository_risks(
            readme_text=readme_text,
            metadata=metadata,
            engineering_signals=engineering_signals,
        )
        resume_bullets = self._build_resume_bullets(
            repository_name=repository_name,
            description=description,
            readme_text=readme_text,
            tech_stack=tech_stack,
            engineering_signals=engineering_signals,
        )
        suggestions = self._build_repository_suggestions(
            readme_text=readme_text,
            engineering_signals=engineering_signals,
            tech_stack=tech_stack,
        )
        summary = self._build_repository_summary(
            repository_name=repository_name,
            description=description,
            tech_stack=tech_stack,
            engineering_signals=engineering_signals,
        )

        return {
            "project_name": repository_name or self._infer_project_name_from_url(repository_url),
            "repository_url": repository_url,
            "summary": summary,
            "tech_stack": tech_stack,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "risks": risks,
            "engineering_signals": engineering_signals,
            "resume_bullets": resume_bullets,
            "suggestions": suggestions,
        }

    def _heuristic_skill_extraction(
        self,
        *,
        repository_name: str,
        description: str,
        readme_text: str,
        languages: List[str],
        topics: List[str],
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        full_text = "\n".join(
            filter(
                None,
                [
                    repository_name,
                    description,
                    readme_text,
                    " ".join(languages),
                    " ".join(topics),
                    self._flatten_metadata(metadata),
                ],
            )
        ).lower()

        language_skills = deduplicate_preserve_order(
            self._normalize_string_list(languages)
            + self._extract_known_terms(full_text, KNOWN_LANGUAGES)
        )
        frameworks = self._extract_known_terms(full_text, KNOWN_FRAMEWORKS)
        databases = self._extract_known_terms(full_text, KNOWN_DATABASES)
        cloud = self._extract_known_terms(full_text, KNOWN_CLOUD_TOOLS)
        tools = self._extract_known_terms(full_text, KNOWN_DEV_TOOLS)
        platforms = self._extract_platform_terms(full_text)
        concepts = self._extract_concept_terms(full_text)

        confidence_notes = self._build_skill_confidence_notes(
            readme_text=readme_text,
            metadata=metadata,
            languages=language_skills,
            frameworks=frameworks,
            databases=databases,
            cloud=cloud,
            tools=tools,
            platforms=platforms,
            concepts=concepts,
        )

        return {
            "languages": language_skills,
            "frameworks": frameworks,
            "tools": tools,
            "platforms": platforms,
            "databases": databases,
            "cloud": cloud,
            "concepts": concepts,
            "confidence_notes": confidence_notes,
        }

    def _heuristic_readme_analysis(
        self,
        *,
        repository_name: str,
        readme_text: str,
    ) -> Dict[str, Any]:
        normalized = readme_text.strip()
        headings = self._extract_readme_headings(normalized)
        detected_stack = self._detect_tech_stack(
            repository_name=repository_name,
            description="",
            readme_text=normalized,
            languages=[],
            topics=[],
            metadata={},
        )
        missing_sections = self._detect_missing_readme_sections(
            headings=headings,
            readme_text=normalized,
        )
        documentation_quality = self._score_documentation_quality(
            readme_text=normalized,
            headings=headings,
            missing_sections=missing_sections,
        )
        strengths = self._build_readme_strengths(
            readme_text=normalized,
            headings=headings,
            missing_sections=missing_sections,
        )
        suggestions = self._build_readme_suggestions(
            readme_text=normalized,
            missing_sections=missing_sections,
        )
        project_summary = self._build_readme_project_summary(
            repository_name=repository_name,
            readme_text=normalized,
            detected_stack=detected_stack,
        )

        return {
            "project_summary": project_summary,
            "documentation_quality": documentation_quality,
            "detected_stack": detected_stack,
            "missing_sections": missing_sections,
            "strengths": strengths,
            "suggestions": suggestions,
        }

    # ------------------------------------------------------------------
    # Detection helpers
    # ------------------------------------------------------------------
    def _detect_tech_stack(
        self,
        *,
        repository_name: str,
        description: str,
        readme_text: str,
        languages: List[str],
        topics: List[str],
        metadata: Dict[str, Any],
    ) -> List[str]:
        full_text = "\n".join(
            filter(
                None,
                [
                    repository_name,
                    description,
                    readme_text,
                    " ".join(languages),
                    " ".join(topics),
                    self._flatten_metadata(metadata),
                ],
            )
        ).lower()

        stack = (
            self._normalize_string_list(languages)
            + self._extract_known_terms(full_text, KNOWN_LANGUAGES)
            + self._extract_known_terms(full_text, KNOWN_FRAMEWORKS)
            + self._extract_known_terms(full_text, KNOWN_DATABASES)
            + self._extract_known_terms(full_text, KNOWN_CLOUD_TOOLS)
            + self._extract_known_terms(full_text, KNOWN_DEV_TOOLS)
            + self._extract_platform_terms(full_text)
        )

        return deduplicate_preserve_order(stack)

    def _detect_engineering_signals(
        self,
        *,
        readme_text: str,
        metadata: Dict[str, Any],
        tech_stack: List[str],
    ) -> Dict[str, List[str]]:
        lowered = f"{readme_text}\n{self._flatten_metadata(metadata)}".lower()
        signals: Dict[str, List[str]] = {}

        for category, keywords in self.ENGINEERING_SIGNAL_PATTERNS.items():
            matches = self._extract_known_terms(lowered, keywords)
            if matches:
                signals[category] = matches

        # metadata/file-pattern derived signals
        file_matches = [
            match.lower() for match in self.FILE_NAME_PATTERN.findall(lowered)
        ]
        if file_matches:
            if any(item in {"dockerfile", "docker-compose", "terraform", "main.tf"} for item in file_matches):
                signals.setdefault("deployment", [])
                signals["deployment"].extend(
                    deduplicate_preserve_order(file_matches)
                )
            if any(item in {"pytest", "jest", "cypress"} for item in file_matches):
                signals.setdefault("testing", [])
                signals["testing"].extend(
                    deduplicate_preserve_order(file_matches)
                )
            if any(item in {"package.json", "pom.xml", "build.gradle", "requirements.txt"} for item in file_matches):
                signals.setdefault("maintainability", [])
                signals["maintainability"].extend(
                    deduplicate_preserve_order(file_matches)
                )

        # tech stack hints
        if any(item in tech_stack for item in ("docker", "kubernetes", "terraform", "github actions")):
            signals.setdefault("deployment", [])
            signals["deployment"].extend(
                [item for item in tech_stack if item in ("docker", "kubernetes", "terraform", "github actions")]
            )

        if any(item in tech_stack for item in ("typescript", "pytest", "jest")):
            signals.setdefault("maintainability", [])
            signals["maintainability"].extend(
                [item for item in tech_stack if item in ("typescript", "pytest", "jest")]
            )

        return {
            key: deduplicate_preserve_order(value)
            for key, value in signals.items()
            if value
        }

    def _detect_missing_readme_sections(
        self,
        *,
        headings: List[str],
        readme_text: str,
    ) -> List[str]:
        normalized_headings = {heading.lower() for heading in headings}
        missing: List[str] = []

        for expected in README_EXPECTED_SECTIONS:
            if expected in normalized_headings:
                continue
            if expected == "overview":
                if len(readme_text.split()) > 30:
                    continue
            if expected == "tech stack":
                if any(
                    token in readme_text.lower()
                    for token in ("tech stack", "technologies", "built with", "stack")
                ):
                    continue
            missing.append(expected)

        return missing

    def _score_documentation_quality(
        self,
        *,
        readme_text: str,
        headings: List[str],
        missing_sections: List[str],
    ) -> str:
        word_count = len(self.WORD_TOKEN_PATTERN.findall(readme_text))
        bullet_count = len(self.BULLET_PATTERN.findall(readme_text))
        heading_count = len(headings)
        link_count = len(self.URL_PATTERN.findall(readme_text))

        score = 0
        if word_count >= 120:
            score += 2
        elif word_count >= 60:
            score += 1

        if heading_count >= 4:
            score += 2
        elif heading_count >= 2:
            score += 1

        if bullet_count >= 3:
            score += 1
        if link_count >= 1:
            score += 1

        if len(missing_sections) <= 2:
            score += 2
        elif len(missing_sections) <= 4:
            score += 1

        if score >= 7:
            return "strong"
        if score >= 5:
            return "good"
        if score >= 3:
            return "fair"
        return "weak"

    # ------------------------------------------------------------------
    # Narrative builders
    # ------------------------------------------------------------------
    def _build_repository_summary(
        self,
        *,
        repository_name: str,
        description: str,
        tech_stack: List[str],
        engineering_signals: Dict[str, List[str]],
    ) -> str:
        project = repository_name or "This repository"
        stack_preview = ", ".join(self._prettify_skill(item) for item in tech_stack[:4])
        signal_preview = ", ".join(
            key.replace("_", " ") for key in list(engineering_signals.keys())[:3]
        )

        if description:
            base = f"{project} appears to be {description.strip().rstrip('.')}"
        else:
            base = f"{project} appears to be a technically oriented software project"

        if stack_preview:
            base += f" built around technologies such as {stack_preview}"
        if signal_preview:
            base += f". The repository shows useful engineering signals around {signal_preview}"

        return base.strip() + "."

    def _build_repository_strengths(
        self,
        *,
        repository_name: str,
        description: str,
        readme_text: str,
        tech_stack: List[str],
        engineering_signals: Dict[str, List[str]],
        metadata: Dict[str, Any],
    ) -> List[str]:
        strengths: List[str] = []

        if description:
            strengths.append("The repository has a project description, which helps establish context quickly.")

        if len(tech_stack) >= 4:
            strengths.append("The project shows a reasonably clear and relevant tech stack.")

        if engineering_signals.get("architecture"):
            strengths.append("There are signals of architectural thinking or modular design.")

        if engineering_signals.get("testing"):
            strengths.append("The repository shows evidence of testing practices or test tooling.")

        if engineering_signals.get("deployment"):
            strengths.append("There are deployment or DevOps signals that strengthen project maturity.")

        if engineering_signals.get("documentation"):
            strengths.append("The README includes documentation-oriented signals that improve project clarity.")

        headings = self._extract_readme_headings(readme_text)
        if len(headings) >= 3:
            strengths.append("The README structure appears organized with multiple sections.")

        if metadata.get("stars") or metadata.get("forks"):
            strengths.append("Repository metadata suggests some external engagement or visibility.")

        return deduplicate_preserve_order(strengths)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_repository_weaknesses(
        self,
        *,
        readme_text: str,
        engineering_signals: Dict[str, List[str]],
        metadata: Dict[str, Any],
    ) -> List[str]:
        weaknesses: List[str] = []

        headings = self._extract_readme_headings(readme_text)
        missing_sections = self._detect_missing_readme_sections(
            headings=headings,
            readme_text=readme_text,
        )

        if not readme_text or len(readme_text.split()) < 40:
            weaknesses.append("README content is limited, making the project harder to evaluate quickly.")

        if len(missing_sections) >= 4:
            weaknesses.append("Several commonly expected README sections are missing.")

        if "testing" not in engineering_signals:
            weaknesses.append("There is limited visible evidence of testing practices.")

        if "deployment" not in engineering_signals:
            weaknesses.append("There is limited visible evidence of deployment or production-readiness workflow.")

        if "architecture" not in engineering_signals:
            weaknesses.append("Architecture or system-design intent is not strongly communicated.")

        if not metadata.get("updated_at") and not metadata.get("pushed_at"):
            weaknesses.append("Repository metadata is limited, reducing visibility into project recency.")

        return deduplicate_preserve_order(weaknesses)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_repository_risks(
        self,
        *,
        readme_text: str,
        metadata: Dict[str, Any],
        engineering_signals: Dict[str, List[str]],
    ) -> List[str]:
        lowered = f"{readme_text}\n{self._flatten_metadata(metadata)}".lower()
        risks: List[str] = []

        if "testing" not in engineering_signals:
            risks.append("Without visible testing signals, project correctness and maintainability are harder to judge.")

        if "deployment" not in engineering_signals:
            risks.append("Lack of deployment evidence may make production-readiness less convincing.")

        for risk_name, keywords in self.RISK_PATTERNS.items():
            if any(keyword in lowered for keyword in keywords):
                readable = risk_name.replace("_", " ")
                risks.append(f"There are signs of {readable} in the repository content.")

        if "security" not in engineering_signals and any(
            keyword in lowered for keyword in ("auth", "authentication", "jwt", "login")
        ):
            risks.append("Security-sensitive functionality is mentioned without strong visible security detail.")

        return deduplicate_preserve_order(risks)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_repository_suggestions(
        self,
        *,
        readme_text: str,
        engineering_signals: Dict[str, List[str]],
        tech_stack: List[str],
    ) -> List[str]:
        suggestions: List[str] = []

        headings = self._extract_readme_headings(readme_text)
        missing_sections = self._detect_missing_readme_sections(
            headings=headings,
            readme_text=readme_text,
        )

        if missing_sections:
            suggestions.append(
                f"Improve the README by adding sections such as {', '.join(missing_sections[:4])}."
            )

        if "testing" not in engineering_signals:
            suggestions.append(
                "Add or document testing strategy to make project quality easier to trust."
            )

        if "deployment" not in engineering_signals:
            suggestions.append(
                "Document deployment, hosting, or CI/CD workflow to strengthen engineering maturity."
            )

        if tech_stack:
            suggestions.append(
                "Explicitly document the tech stack and key architectural choices near the top of the README."
            )

        suggestions.append(
            "Add concrete usage examples, screenshots, or architecture notes to make the project easier to evaluate."
        )

        return deduplicate_preserve_order(suggestions)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_resume_bullets(
        self,
        *,
        repository_name: str,
        description: str,
        readme_text: str,
        tech_stack: List[str],
        engineering_signals: Dict[str, List[str]],
    ) -> List[str]:
        project_name = repository_name or "project"
        stack_preview = [self._prettify_skill(item) for item in tech_stack[:4]]
        bullets: List[str] = []

        if stack_preview:
            bullets.append(
                f"Built {project_name} using {', '.join(stack_preview)}, demonstrating hands-on development of a software solution."
            )

        if engineering_signals.get("architecture"):
            bullets.append(
                f"Designed or documented architectural elements in {project_name}, improving clarity around system structure and component responsibilities."
            )

        if engineering_signals.get("deployment"):
            deploy_items = ", ".join(
                self._prettify_skill(item) for item in engineering_signals["deployment"][:3]
            )
            bullets.append(
                f"Integrated deployment or infrastructure-related practices in {project_name}, including technologies such as {deploy_items}."
            )

        if engineering_signals.get("testing"):
            test_items = ", ".join(
                self._prettify_skill(item) for item in engineering_signals["testing"][:3]
            )
            bullets.append(
                f"Applied testing-related practices in {project_name}, with visible signals such as {test_items}."
            )

        if not bullets and description:
            bullets.append(
                f"Developed {project_name}, a project focused on {description.strip().rstrip('.')}, and communicated implementation details through repository documentation."
            )

        if not bullets:
            bullets.append(
                f"Developed and documented {project_name}, demonstrating practical software engineering and technical communication skills."
            )

        return deduplicate_preserve_order(bullets)[:5]

    def _build_skill_confidence_notes(
        self,
        *,
        readme_text: str,
        metadata: Dict[str, Any],
        languages: List[str],
        frameworks: List[str],
        databases: List[str],
        cloud: List[str],
        tools: List[str],
        platforms: List[str],
        concepts: List[str],
    ) -> List[str]:
        notes: List[str] = []

        if languages:
            notes.append(
                f"Languages were inferred from explicit repository language signals and text mentions: {', '.join(self._prettify_skill(x) for x in languages[:4])}."
            )
        if frameworks or databases or cloud:
            notes.append(
                "Framework, database, and cloud signals were extracted from README, topics, and metadata evidence."
            )
        if concepts:
            notes.append(
                "Concepts were inferred from documentation language and project description, so they should be treated as evidence-backed but higher-level signals."
            )
        if not readme_text:
            notes.append(
                "Confidence is lower because README content is missing or very limited."
            )
        if metadata:
            notes.append(
                "Repository metadata contributed additional context for skill extraction."
            )

        return deduplicate_preserve_order(notes)[:5]

    def _build_readme_strengths(
        self,
        *,
        readme_text: str,
        headings: List[str],
        missing_sections: List[str],
    ) -> List[str]:
        strengths: List[str] = []

        if len(readme_text.split()) >= 100:
            strengths.append("The README provides a meaningful amount of project context.")

        if len(headings) >= 3:
            strengths.append("The README uses section headings that improve readability.")

        if len(self.URL_PATTERN.findall(readme_text)) >= 1:
            strengths.append("The README includes links that may help with navigation or verification.")

        if len(missing_sections) <= 2:
            strengths.append("Most commonly expected README sections are present or reasonably implied.")

        if len(self.BULLET_PATTERN.findall(readme_text)) >= 3:
            strengths.append("Bullet-based formatting improves scanability.")

        return deduplicate_preserve_order(strengths)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_readme_suggestions(
        self,
        *,
        readme_text: str,
        missing_sections: List[str],
    ) -> List[str]:
        suggestions: List[str] = []

        if missing_sections:
            suggestions.append(
                f"Add missing README sections such as {', '.join(missing_sections[:4])}."
            )

        if "screenshot" not in readme_text.lower() and "demo" not in readme_text.lower():
            suggestions.append(
                "Consider adding screenshots, demo links, or sample output to make the project easier to understand quickly."
            )

        if "installation" not in readme_text.lower() and "setup" not in readme_text.lower():
            suggestions.append(
                "Include setup or installation steps so others can run the project more easily."
            )

        if "usage" not in readme_text.lower():
            suggestions.append(
                "Add a short usage section showing how the project is used in practice."
            )

        return deduplicate_preserve_order(suggestions)[: settings.ATS_MAX_SUGGESTIONS]

    def _build_readme_project_summary(
        self,
        *,
        repository_name: str,
        readme_text: str,
        detected_stack: List[str],
    ) -> str:
        project = repository_name or "This project"
        first_paragraph = self._extract_first_meaningful_paragraph(readme_text)
        stack_preview = ", ".join(self._prettify_skill(item) for item in detected_stack[:4])

        if first_paragraph:
            summary = f"{project} is described as: {first_paragraph.strip().rstrip('.')}"
        else:
            summary = f"{project} appears to be a software project with documented repository content"

        if stack_preview:
            summary += f", using technologies such as {stack_preview}"

        return summary.strip() + "."

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------
    def _extract_request_payload(self, request: Any) -> Dict[str, Any]:
        if request is None:
            raise ValueError("GitHub analysis request is required.")

        if isinstance(request, dict):
            return dict(request)

        if hasattr(request, "model_dump"):
            return request.model_dump()

        if hasattr(request, "dict"):
            return request.dict()  # type: ignore[call-arg]

        if hasattr(request, "__dict__"):
            return vars(request)

        raise ValueError("Unsupported request payload type.")

    @staticmethod
    def _safe_str(value: Optional[Any]) -> str:
        return "" if value is None else str(value).strip()

    def _prepare_readme_text(self, value: Any) -> str:
        text = self._safe_str(value)
        if not text:
            return ""
        if len(text) > MAX_README_CHARS:
            raise ValueError(
                f"readme_text exceeds maximum length of {MAX_README_CHARS} characters."
            )
        return text

    def _normalize_string_list(self, value: Any) -> List[str]:
        if not value:
            return []

        items: List[str] = []

        if isinstance(value, list):
            for item in value:
                cleaned = self._safe_str(item)
                if cleaned:
                    items.append(normalize_skill_name(cleaned))
        elif isinstance(value, str):
            parts = re.split(r"[,\n;/]+", value)
            for part in parts:
                cleaned = self._safe_str(part)
                if cleaned:
                    items.append(normalize_skill_name(cleaned))

        return deduplicate_preserve_order(items)

    def _normalize_metadata(self, value: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            return dict(value)
        return {}

    def _flatten_metadata(self, metadata: Dict[str, Any]) -> str:
        chunks: List[str] = []
        for key, value in metadata.items():
            if isinstance(value, (list, tuple, set)):
                chunks.append(f"{key}: {' '.join(map(str, value))}")
            elif isinstance(value, dict):
                inner = " ".join(f"{k} {v}" for k, v in value.items())
                chunks.append(f"{key}: {inner}")
            else:
                chunks.append(f"{key}: {value}")
        return "\n".join(chunks)

    def _extract_known_terms(self, text: str, terms: Iterable[str]) -> List[str]:
        matches: List[str] = []
        padded = f" {text.lower()} "
        for term in terms:
            if re.search(self._build_term_pattern(term), padded, re.IGNORECASE):
                matches.append(normalize_skill_name(term))
        return deduplicate_preserve_order(matches)

    def _extract_platform_terms(self, text: str) -> List[str]:
        platform_terms = (
            "rest api",
            "microservices",
            "distributed systems",
            "web application",
            "mobile application",
            "full stack",
            "backend",
            "frontend",
            "api gateway",
            "containerization",
        )
        return self._extract_known_terms(text, platform_terms)

    def _extract_concept_terms(self, text: str) -> List[str]:
        concept_terms = (
            "authentication",
            "authorization",
            "security",
            "testing",
            "debugging",
            "performance optimization",
            "system design",
            "api design",
            "database design",
            "observability",
            "scalability",
            "maintainability",
            "automation",
            "data processing",
            "machine learning",
            "deep learning",
        )
        return self._extract_known_terms(text, concept_terms)

    def _extract_readme_headings(self, readme_text: str) -> List[str]:
        headings = [match.strip().lower() for match in self.HEADING_PATTERN.findall(readme_text)]
        return deduplicate_preserve_order(headings)

    def _extract_first_meaningful_paragraph(self, readme_text: str) -> str:
        paragraphs = [part.strip() for part in readme_text.split("\n\n") if part.strip()]
        for paragraph in paragraphs:
            if paragraph.startswith("#"):
                continue
            if len(paragraph.split()) >= 8:
                return paragraph[:280]
        return ""

    @staticmethod
    def _infer_project_name_from_url(repository_url: str) -> str:
        if not repository_url:
            return ""
        cleaned = repository_url.rstrip("/")
        return cleaned.split("/")[-1] if "/" in cleaned else cleaned

    @staticmethod
    def _build_term_pattern(term: str) -> str:
        escaped = re.escape(term.strip())
        escaped = escaped.replace(r"\ ", r"[\s\-/]+")
        return rf"(?<!\w){escaped}(?!\w)"

    @staticmethod
    def _prettify_skill(skill: str) -> str:
        normalized = normalize_skill_name(skill)
        special_map = {
            "aws": "AWS",
            "gcp": "GCP",
            "ci/cd": "CI/CD",
            "github actions": "GitHub Actions",
            "next.js": "Next.js",
            "node.js": "Node.js",
            "postgresql": "PostgreSQL",
            "mysql": "MySQL",
            "typescript": "TypeScript",
            "javascript": "JavaScript",
            "python": "Python",
            "java": "Java",
            "jwt": "JWT",
            "jpa": "JPA",
            "rest api": "REST API",
            "api design": "API Design",
            "database design": "Database Design",
            "system design": "System Design",
            "machine learning": "Machine Learning",
            "deep learning": "Deep Learning",
        }
        return special_map.get(normalized, normalized.title())

    # ------------------------------------------------------------------
    # LLM integration
    # ------------------------------------------------------------------
    def _build_llm_client(self) -> Optional[Any]:
        if not settings.is_llm_configured:
            return None
        if LLMClient is None:
            return None
        try:
            return LLMClient()
        except Exception:
            return None

    def _try_llm_repository_analysis(
        self,
        *,
        repository_url: str,
        repository_name: str,
        description: str,
        readme_text: str,
        languages: List[str],
        topics: List[str],
        metadata: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "github_analysis",
                repository_url=repository_url or "N/A",
                repository_name=repository_name or "N/A",
                description=description or "N/A",
                readme_text=readme_text or "N/A",
                languages=", ".join(languages) if languages else "N/A",
                topics=", ".join(topics) if topics else "N/A",
                metadata=str(metadata) if metadata else "N/A",
            )

            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=prompt["system"],
                user_prompt=prompt["user"],
                temperature=0.1,
                max_tokens=1800,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    def _try_llm_skill_extraction(
        self,
        *,
        repository_name: str,
        description: str,
        readme_text: str,
        languages: List[str],
        topics: List[str],
        metadata: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "github_skill_extraction",
                repository_name=repository_name or "N/A",
                description=description or "N/A",
                readme_text=readme_text or "N/A",
                languages=", ".join(languages) if languages else "N/A",
                topics=", ".join(topics) if topics else "N/A",
                metadata=str(metadata) if metadata else "N/A",
            )

            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=prompt["system"],
                user_prompt=prompt["user"],
                temperature=0.0,
                max_tokens=1400,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    def _try_llm_readme_analysis(
        self,
        *,
        repository_name: str,
        readme_text: str,
    ) -> Optional[Dict[str, Any]]:
        if not self.llm_client:
            return None

        try:
            prompt = format_prompt(
                "github_readme_analysis",
                repository_name=repository_name or "N/A",
                readme_text=readme_text or "N/A",
            )

            raw = self.llm_client.generate_json(  # type: ignore[attr-defined]
                system_prompt=prompt["system"],
                user_prompt=prompt["user"],
                temperature=0.1,
                max_tokens=1200,
            )
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Merge helpers
    # ------------------------------------------------------------------
    def _merge_repository_analysis(
        self,
        base: Dict[str, Any],
        llm: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = dict(base)

        for key in ("project_name", "repository_url", "summary"):
            llm_value = self._safe_str(llm.get(key))
            if llm_value:
                merged[key] = llm_value

        for key in ("tech_stack", "strengths", "weaknesses", "risks", "resume_bullets", "suggestions"):
            merged[key] = deduplicate_preserve_order(
                list(map(str, merged.get(key, []))) + self._normalize_string_list(llm.get(key))
            )[: settings.ATS_MAX_SUGGESTIONS if key != "tech_stack" else 20]

        llm_engineering = llm.get("engineering_signals")
        if isinstance(llm_engineering, dict):
            combined_engineering = dict(merged.get("engineering_signals", {}))
            for signal, values in llm_engineering.items():
                current = list(map(str, combined_engineering.get(signal, [])))
                current.extend(self._normalize_string_list(values))
                combined_engineering[signal] = deduplicate_preserve_order(current)
            merged["engineering_signals"] = combined_engineering

        return merged

    def _merge_skill_extraction(
        self,
        base: Dict[str, Any],
        llm: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = dict(base)
        for key in ("languages", "frameworks", "tools", "platforms", "databases", "cloud", "concepts", "confidence_notes"):
            merged[key] = deduplicate_preserve_order(
                list(map(str, merged.get(key, []))) + self._normalize_string_list(llm.get(key))
            )[:20 if key != "confidence_notes" else 5]
        return merged

    def _merge_readme_analysis(
        self,
        base: Dict[str, Any],
        llm: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = dict(base)

        for key in ("project_summary", "documentation_quality"):
            llm_value = self._safe_str(llm.get(key))
            if llm_value:
                merged[key] = llm_value

        for key in ("detected_stack", "missing_sections", "strengths", "suggestions"):
            merged[key] = deduplicate_preserve_order(
                list(map(str, merged.get(key, []))) + self._normalize_string_list(llm.get(key))
            )[:20 if key == "detected_stack" else settings.ATS_MAX_SUGGESTIONS]

        return merged