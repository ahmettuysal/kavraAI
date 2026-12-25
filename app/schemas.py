"""Yapay zeka JSON çıktıları için Pydantic doğrulama şemaları."""

from typing import List, Optional
from pydantic import BaseModel, Field


class KeyConceptSchema(BaseModel):
    term: str
    simple_definition: str = ""


class TopicExampleSchema(BaseModel):
    level: str = "Orta"
    title: str = "Somut Örnek"
    scenario: str = ""
    step_by_step: List[str] = Field(default_factory=list)
    takeaway: str = ""


class ReinforcementQuestionSchema(BaseModel):
    level: str = "Orta"
    question: str
    hint: str = "Metindeki ana fikri düşün."
    answer: str = ""


class TopicSchema(BaseModel):
    title: str
    difficulty: str = "Temel"
    source_ref: str = ""
    simple_summary: str
    analogy: str = ""
    examples: List[TopicExampleSchema] = Field(default_factory=list)
    key_concepts: List[KeyConceptSchema] = Field(default_factory=list)
    reinforcement_questions: List[ReinforcementQuestionSchema] = Field(default_factory=list)


class DocumentAnalysisSchema(BaseModel):
    overview_simple: str
    big_picture_analogy: str = ""
    study_roadmap: List[str] = Field(default_factory=list)
    key_takeaways: List[str] = Field(default_factory=list)
    topics: List[TopicSchema] = Field(default_factory=list)


class TopicOutlineItemSchema(BaseModel):
    title: str
    difficulty: str = "Temel"
    source_ref: str = ""


class DocumentOutlineSchema(BaseModel):
    overview_simple: str
    big_picture_analogy: str = ""
    study_roadmap: List[str] = Field(default_factory=list)
    key_takeaways: List[str] = Field(default_factory=list)
    topics_outline: List[TopicOutlineItemSchema] = Field(default_factory=list)


class QuizQuestionSchema(BaseModel):
    topic_id: Optional[int] = None
    topic_title: str = ""
    question: str
    options: List[str]
    correct_index: int = 0
    explanation: str = ""
    difficulty: str = "Orta"
    bloom_level: str = "Kavrama"
    source_ref: str = ""


class QuizResponseSchema(BaseModel):
    questions: List[QuizQuestionSchema] = Field(default_factory=list)


class MicroCheckSchema(BaseModel):
    question: str
    answer: str = ""


class ReexplanationSchema(BaseModel):
    explanation: str
    fresh_analogy: str = ""
    common_mistakes: List[str] = Field(default_factory=list)
    memory_tip: str = ""
    micro_checks: List[MicroCheckSchema] = Field(default_factory=list)


class MoreExamplesSchema(BaseModel):
    examples: List[TopicExampleSchema] = Field(default_factory=list)


class ChatAnswerSchema(BaseModel):
    answer: str
    in_document: bool = True
    citations: List[str] = Field(default_factory=list)
    follow_ups: List[str] = Field(default_factory=list)


class ArticleSectionSchema(BaseModel):
    heading: str = "Bölüm"
    summary: str = ""
    source_ref: str = ""


class GlossaryItemSchema(BaseModel):
    term: str
    definition: str = ""


class ArticleMethodSchema(BaseModel):
    name: str
    description: str = ""
    result: str = ""
    source_ref: str = ""


class BestMethodSchema(BaseModel):
    name: str = ""
    reason: str = ""
    metric_or_evidence: str = ""
    source_ref: str = ""


class ArticleSummarySchema(BaseModel):
    tldr: str
    key_points: List[str] = Field(default_factory=list)
    methods_used: List[ArticleMethodSchema] = Field(default_factory=list)
    best_method: Optional[BestMethodSchema] = None
    sections: List[ArticleSectionSchema] = Field(default_factory=list)
    glossary: List[GlossaryItemSchema] = Field(default_factory=list)
    conclusion: str = ""


class DiagramNodeSchema(BaseModel):
    id: str
    label: str = ""
    layer: int = 0
    value: str = ""


class DiagramEdgeSchema(BaseModel):
    source: str
    target: str
    label: str = ""


class DiagramSpecSchema(BaseModel):
    kind: str = "card"
    nodes: List[DiagramNodeSchema] = Field(default_factory=list)
    edges: List[DiagramEdgeSchema] = Field(default_factory=list)


class TopicLessonSchema(BaseModel):
    simple_summary: str
    analogy: str = ""


class VisualQuestionSchema(BaseModel):
    title: str
    difficulty: str = "Kolay"
    source_ref: str = ""
    topic_title: str = ""
    page_number: Optional[int] = None
    is_generated: bool = False
    problem_statement: str = ""
    given_data: List[str] = Field(default_factory=list)
    formula_hint: str = ""
    solution_steps: List[str] = Field(default_factory=list)
    final_answer: str = ""
    diagram_spec: Optional[DiagramSpecSchema] = None


class VisualQuestionsResponseSchema(BaseModel):
    has_solved_examples: bool = False
    summary_note: str = ""
    questions: List[VisualQuestionSchema] = Field(default_factory=list)


class VisualTranscriptionItemSchema(BaseModel):
    page_number: int
    description: str = ""


class VisualTranscriptionBatchSchema(BaseModel):
    pages: List[VisualTranscriptionItemSchema] = Field(default_factory=list)
