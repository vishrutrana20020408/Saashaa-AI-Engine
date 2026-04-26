# AI Engine

AI Engine is the Python-based intelligence layer for the Interview System / Resume Management System project.

It is designed to work with the existing backend and frontend architecture you have already established, and provides modular AI-driven capabilities for:

- ATS scoring
- Resume analysis
- Resume tailoring
- Interview question generation
- Interview feedback and scoring
- Speech-turn understanding
- GitHub repository analysis
- Multilingual understanding

The service is built with FastAPI and follows a structured, backend-aligned architecture so it can integrate cleanly with the Spring Boot backend and the frontend workflows already defined in the project.

---

# Local Setup

Recommended Python version: `3.11`.

Install dependencies with:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If you are running on Windows, use Python 3.11 or 3.12 for the most reliable local experience. Python 3.14 can work with the pinned versions in `requirements.txt` because `pydantic-core` now resolves to a prebuilt wheel for Windows, but if you encounter build issues then switch to Python 3.11 or run the service in Docker.

---

# Project Purpose

This AI Engine exists as a separate service so that AI-related logic stays modular, scalable, and easier to maintain.

Instead of putting prompt logic, scoring heuristics, GitHub analysis, interview logic, and multilingual processing directly inside the main backend, this service centralizes those concerns behind clean HTTP APIs.

That makes it easier to:

- evolve AI features independently
- swap LLM providers later
- add embeddings, speech, and vector search later
- keep backend controllers and business services cleaner
- preserve the architecture ideology of the larger project

---

# Core Capabilities

## 1. ATS
The ATS module evaluates resumes against job descriptions and returns:

- ATS score
- score band
- matched keywords
- missing keywords
- section-wise scoring
- strengths
- weaknesses
- actionable suggestions

## 2. Resume Analysis
The resume analysis module parses resume text and produces:

- parsed sections
- detected skills
- detected role alignment
- strengths
- weaknesses
- section observations
- missing elements
- improvement suggestions

## 3. Resume Tailoring
The resume tailoring module helps align a resume to a job description while preserving truthfulness.

It supports:

- extraction of tools/technologies from a JD
- tailoring of summary, skills, experience, and project emphasis
- tool-answer aware tailoring
- ATS-before / ATS-after estimation
- safe keyword prioritization without inventing experience

## 4. Interview
The interview module supports:

- question generation
- feedback generation
- answer scoring
- speech-turn processing

This makes it suitable for mock interview flows, AI Interview Taker features, and guided interview practice.

## 5. GitHub Analysis
The GitHub module analyzes repositories and README content to produce:

- tech stack extraction
- engineering signal detection
- strengths and weaknesses
- risks
- README quality analysis
- resume-ready bullets
- skill extraction for profile/resume enhancement

## 6. Multilingual Understanding
The multilingual module helps normalize mixed-language or non-English content for:

- resume workflows
- job description understanding
- interview workflows
- translation-aware AI processing
