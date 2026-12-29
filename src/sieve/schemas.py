"""Pydantic schemas for benchmark datasets, CV/bootstrap metrics, ablations, and reports."""

from pydantic import BaseModel, Field


class RetrievalSample(BaseModel):
    query_id: str
    query: str
    expected_doc_id: str


class RetrievalDocument(BaseModel):
    doc_id: str
    title: str
    text: str


class MethodBenchmarkResult(BaseModel):
    method_name: str
    track: str
    top1_accuracy: float = Field(..., ge=0.0, le=1.0)
    mrr_at_3: float = Field(..., ge=0.0, le=1.0)
    macro_f1: float = Field(..., ge=0.0, le=1.0)
    p50_latency_ms: float = Field(..., ge=0.0)
    p95_latency_ms: float = Field(..., ge=0.0)
    peak_alloc_kb: float = Field(..., ge=0.0)
    cv_macro_f1_mean: float | None = None
    cv_macro_f1_std: float | None = None
    ci_95_low: float | None = None
    ci_95_high: float | None = None


class AblationEntry(BaseModel):
    ablation_name: str
    feature_count: int
    macro_f1: float
    delta_vs_full: float


class WeightGridEntry(BaseModel):
    w_word: float
    w_char: float
    w_lex: float
    top1_accuracy: float
    mrr_at_3: float


class ComparisonReport(BaseModel):
    suite_name: str
    sample_count: int
    results: list[MethodBenchmarkResult]
    ablations: list[AblationEntry] = Field(default_factory=list)
    weight_grid: list[WeightGridEntry] = Field(default_factory=list)
    confusion_matrix: list[list[int]] = Field(default_factory=list)
    classification_summary: str = ""
    significance_p_value: float | None = None
    recommended_architecture: str
    rationale: str
