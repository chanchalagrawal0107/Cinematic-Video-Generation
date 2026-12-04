"""Storyboard contract (README §5). Every module reads and writes these models.

Two layers:
- *LLM output* models (Analysis, ScenePlan, StoryboardPlan): only what the LLM decides. Their JSON schema is passed to
  Ollama's `format`, so decoding is constrained to valid JSON with valid enum values.
- *Pipeline* models (Scene, Storyboard): add what code fills in later (ids, timing, assets, licences, QA).
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

ContentType = Literal["narrative", "educational", "historical", "commercial", "documentary"]
CameraAngle = Literal["extreme wide", "wide", "medium", "medium close-up", "close-up", "extreme close-up",
                      "aerial", "low angle", "high angle", "over-the-shoulder"]
CameraMove = Literal["static", "slow dolly in", "slow dolly out", "pan left", "pan right", "tilt up", "tilt down",
                     "tracking", "crane up", "orbit", "handheld", "slow zoom in"]
Transition = Literal["cut", "fade", "dissolve", "wipe", "fade to black"]
SourceType = Literal["stock_video", "stock_image", "ai_video", "ai_image_i2v", "ai_image_kenburns"]


# ---------- LLM call 1: analysis ----------

class Character(BaseModel):
    id: str = Field(description="short lowercase English id, e.g. 'fisherman'")
    name_original: str = Field(description="name or role exactly as written in the source language")
    role: str = Field(description="role in the story, in English")
    bible: str = Field(description="fixed English visual description reused verbatim in every prompt: age, build, skin, "
                                   "hair, face, clothing, accessories. Culturally and historically appropriate.")


class Analysis(BaseModel):
    summary: str = Field(description="1-2 sentence English summary of the meaning")
    language_register: str = Field(description="Arabic: 'MSA' or a dialect name (e.g. 'Egyptian Arabic'); "
                                               "other languages: the language name in English (e.g. 'English')")
    content_type: ContentType
    main_subject: str
    time_of_day: str = Field(description="e.g. 'early morning / dawn'; 'unspecified' if not stated or implied")
    period: str = Field(description="historical period or 'contemporary'; 'unspecified' if unknown")
    locations: list[str] = Field(description="places, in English (keep proper names, transliterated)")
    environment: str = Field(description="e.g. 'seaside', 'dense forest', 'old city market'")
    characters: list[Character]
    objects: list[str]
    actions: list[str] = Field(description="key actions/events in story order")
    lighting: str
    mood: str
    visual_style: str = Field(description="e.g. 'cinematic realism', 'documentary', 'educational illustration'")
    key_concepts: list[str] = Field(description="educational/scientific concepts in order; empty for pure stories")
    cultural_notes: str = Field(description="culturally relevant details to respect (dress, architecture, customs)")
    speculative_notes: str = Field(description="for historical content: which visual details are inferred rather than "
                                               "stated or documented; empty string otherwise")


# ---------- LLM call 2: storyboard ----------

class ScenePlan(BaseModel):
    clause_ids: list[int] = Field(description="ids of the source clauses narrated in this scene, ascending; "
                                              "empty only for a short silent establishing/b-roll shot")
    description: str = Field(min_length=25, description="what the viewer sees in this specific shot, one concrete English sentence")
    prompt: str = Field(min_length=120, description="English text-to-video prompt, 40-70 words of natural descriptive prose")
    negative_prompt: str
    characters: list[str] = Field(description="character ids present")
    location: str
    environment: str
    actions: list[str]
    camera_angle: CameraAngle
    camera_movement: CameraMove
    lighting: str
    atmosphere: str
    transition: Transition = Field(description="transition INTO the next scene")
    search_queries: list[str] = Field(description="2-3 English stock-footage queries of 3-6 words each describing "
                                                  "subject + action + setting (not single keywords)")
    required_assets: list[str]


class StoryboardPlan(BaseModel):
    scenes: list[ScenePlan]


# ---------- pipeline models ----------

class CharacterRef(Character):
    seed: int
    reference_image: Optional[str] = None


class Scene(ScenePlan):
    id: str
    source_text: str = Field(description="verbatim source clauses for this scene")
    narration: str
    subtitle: str
    duration_s: float
    source_type: Optional[SourceType] = None
    provider: Optional[str] = None
    license: Optional[str] = None
    author: Optional[str] = None
    source_url: Optional[str] = None
    route_reason: Optional[str] = None
    qa_score: Optional[float] = None
    qa_passed: Optional[bool] = None
    asset_path: Optional[str] = None
    audio_path: Optional[str] = None
    seed: Optional[int] = None  # AI render seed; set (and bumped) by scene regeneration


class Storyboard(BaseModel):
    job_id: str
    language: str  # a config.yaml `languages` code
    style: str
    aspect_ratio: Literal["16:9", "9:16", "1:1"]
    source_text: str
    analysis: Analysis
    characters: list[CharacterRef]
    scenes: list[Scene]
    estimated_duration_s: float
    llm: str
    target_s: Optional[float] = None  # requested length; narrated scenes are stretched to reach it (b-roll + music)
    narration_wer: Optional[float] = None  # Whisper transcript of narration.wav vs the narration text (Phase 5 QA)
    timings_s: dict[str, float] = {}
