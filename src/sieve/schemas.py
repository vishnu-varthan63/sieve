"""Pydantic schemas for benchmark datasets, metrics, and comparison reports."""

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


class ComparisonReport(BaseModel):
    suite_name: str
    sample_count: int
    results: list[MethodBenchmarkResult]
    recommended_architecture: str
    rationale: str
