"""Modèles Pydantic partagés par les agents et les services."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Erreurs et constats génériques
# ---------------------------------------------------------------------------


class AgentIssue(BaseModel):
    """Anomalie, avertissement ou information produit par un agent."""

    code: str
    message: str
    severity: Literal["error", "warning", "info"] = "warning"
    row_number: int | None = Field(default=None, ge=1)
    field: str | None = None


# ---------------------------------------------------------------------------
# Portefeuille (Read Portfolio Agent)
# ---------------------------------------------------------------------------


class PortfolioPositionInput(BaseModel):
    """Ligne d'entrée du fichier JSON, avant affectation du numéro de ligne."""

    model_config = ConfigDict(extra="ignore")

    symbol: str
    sector: str
    quantity: float
    purchase_price: float
    total_invested: float
    purchase_date: date

    @field_validator("symbol", mode="before")
    @classmethod
    def _validate_symbol(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        symbol = value.strip().upper()
        if not symbol:
            raise ValueError("le symbole ne peut pas être vide")
        if len(symbol) > 20:
            raise ValueError("le symbole dépasse 20 caractères")
        allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-^")
        if symbol[0] not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" or any(
            ch not in allowed for ch in symbol
        ):
            raise ValueError(
                "symbole invalide (lettres, chiffres, '.', '-' ou '^' attendus)"
            )
        return symbol

    @field_validator("sector", mode="before")
    @classmethod
    def _validate_sector(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        sector = value.strip()
        if not sector:
            raise ValueError("le secteur ne peut pas être vide")
        if len(sector) > 80:
            raise ValueError("le secteur dépasse 80 caractères")
        return sector

    @field_validator("quantity", "purchase_price", "total_invested", mode="before")
    @classmethod
    def _validate_positive_number(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("une valeur numérique est attendue")
        if isinstance(value, (int, float)):
            number = float(value)
            if number != number:  # NaN
                raise ValueError("la valeur doit être un nombre fini")
            if number in (float("inf"), float("-inf")):
                raise ValueError("la valeur doit être un nombre fini")
            if number <= 0:
                raise ValueError("la valeur doit être strictement positive")
            return number
        return value

    @field_validator("purchase_date", mode="before")
    @classmethod
    def _validate_purchase_date(cls, value: object) -> object:
        if isinstance(value, datetime):
            raise ValueError("date attendue au format AAAA-MM-JJ (sans heure)")
        if isinstance(value, date):
            return value
        if isinstance(value, str):
            text = value.strip()
            try:
                return date.fromisoformat(text)
            except ValueError as exc:
                raise ValueError("date invalide (format attendu AAAA-MM-JJ)") from exc
        return value


class PortfolioPosition(PortfolioPositionInput):
    """Position valide, avec son numéro de ligne d'origine (commençant à 1)."""

    row_number: int = Field(ge=1)


class SectorAllocation(BaseModel):
    sector: str
    amount: float
    weight: float = Field(ge=0.0, le=1.0)
    lots: int = Field(ge=0)


class PositionWeight(BaseModel):
    symbol: str
    amount: float
    weight: float = Field(ge=0.0, le=1.0)
    lots: int = Field(ge=1)
    sectors: list[str] = Field(default_factory=list)


class PortfolioReport(BaseModel):
    """Résultat structuré du Read Portfolio Agent."""

    status: Literal["complete", "partial", "failed"]
    as_of: datetime
    source_path: str | None = None
    total_rows: int = 0
    valid_rows: int = 0
    invalid_rows: int = 0
    positions: list[PortfolioPosition] = Field(default_factory=list)
    total_invested: float = 0.0
    position_count: int = 0
    sector_count: int = 0
    sector_allocation: list[SectorAllocation] = Field(default_factory=list)
    position_weights: list[PositionWeight] = Field(default_factory=list)
    top_position_weight: float = 0.0
    top3_weight: float = 0.0
    sector_hhi: float = 0.0
    position_hhi: float = 0.0
    cost_weighted_average_age_days: float = 0.0
    oldest_purchase_date: date | None = None
    newest_purchase_date: date | None = None
    warning_count: int = 0
    error_count: int = 0
    issues: list[AgentIssue] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)

    @property
    def is_usable(self) -> bool:
        return self.status != "failed" and self.valid_rows > 0


# ---------------------------------------------------------------------------
# Recherche web (Search Agent)
# ---------------------------------------------------------------------------

SearchStatus = Literal["complete", "partial", "empty", "failed", "skipped"]


class SearchQuery(BaseModel):
    query: str = Field(min_length=3, max_length=400)
    category: Literal["symbol", "sector", "market"]
    topic: Literal["general", "news", "finance"] = "news"
    time_range: Literal["day", "week", "month", "year"] | None = "month"
    symbol: str | None = None
    sector: str | None = None


class SearchSource(BaseModel):
    id: str = Field(pattern=r"^S\d+$")
    title: str
    url: str
    domain: str
    published_date: date | None = None
    retrieved_at: datetime
    snippet: str = ""
    query: str | None = None
    score: float | None = None


class SearchClaim(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    category: Literal["market_landscape", "asset", "trend", "risk"]
    text: str = Field(min_length=5, max_length=800)
    source_ids: list[str] = Field(min_length=1, max_length=6)
    symbols: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("symbols", mode="before")
    @classmethod
    def _default_symbols(cls, value: object) -> object:
        return [] if value is None else value


class SearchSynthesis(BaseModel):
    """Sortie structurée attendue du LLM de synthèse."""

    claims: list[SearchClaim] = Field(default_factory=list, max_length=20)
    unavailable_topics: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("unavailable_topics", mode="before")
    @classmethod
    def _default_unavailable(cls, value: object) -> object:
        return [] if value is None else value


class SearchQueryFailure(BaseModel):
    query: str
    category: Literal["symbol", "sector", "market"]
    error: str
    retryable: bool


class SearchReport(BaseModel):
    """Résultat structuré du Search Agent."""

    status: SearchStatus
    as_of: datetime
    queries_planned: list[SearchQuery] = Field(default_factory=list)
    queries_executed: int = 0
    queries_failed: list[SearchQueryFailure] = Field(default_factory=list)
    sources: list[SearchSource] = Field(default_factory=list)
    claims: list[SearchClaim] = Field(default_factory=list)
    unavailable_topics: list[str] = Field(default_factory=list)
    unsearched_symbols: list[str] = Field(default_factory=list)
    issues: list[AgentIssue] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    retryable_failure: bool = False

    @property
    def has_market_context(self) -> bool:
        return self.status in ("complete", "partial") and bool(self.sources and self.claims)


# ---------------------------------------------------------------------------
# Analyse consolidée (Analysis Service)
# ---------------------------------------------------------------------------


class ConcentrationAssessment(BaseModel):
    sector_hhi: float = Field(ge=0.0, le=1.0)
    position_hhi: float = Field(ge=0.0, le=1.0)
    sector_level: Literal["faible", "modérée", "élevée"]
    position_level: Literal["faible", "modérée", "élevée"]


class AnalysisFinding(BaseModel):
    id: str = Field(pattern=r"^F\d+$")
    category: Literal[
        "portfolio",
        "allocation",
        "concentration",
        "holding_period",
        "data_quality",
        "market_context",
        "performance",
        "risk",
    ]
    statement: str
    kind: Literal["fact", "limitation"] = "fact"


class UnavailableMetric(BaseModel):
    metric: str
    reason: str
    required_data: str


class AnalysisReport(BaseModel):
    """Synthèse déterministe croisant portefeuille et recherche."""

    status: Literal["complete", "failed"] = "complete"
    as_of: datetime
    total_invested: float = 0.0
    position_count: int = 0
    sector_count: int = 0
    concentration: ConcentrationAssessment | None = None
    top_sector: SectorAllocation | None = None
    top_position: PositionWeight | None = None
    cost_weighted_average_age_days: float = 0.0
    findings: list[AnalysisFinding] = Field(default_factory=list)
    unavailable_metrics: list[UnavailableMetric] = Field(default_factory=list)
    market_context_available: bool = False
    search_status: str = "skipped"
    source_count: int = 0
    claim_count: int = 0
    methodology_notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Rapport (Document Writer Agent)
# ---------------------------------------------------------------------------


class Recommendation(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(min_length=3, max_length=140)
    observation: str = Field(min_length=10, max_length=1000)
    evidence_refs: list[str] = Field(min_length=1, max_length=6)
    rationale: str = Field(min_length=10, max_length=1200)
    limits: str = Field(min_length=5, max_length=800)


class ReportDraft(BaseModel):
    """Brouillon structuré demandé au LLM ; les références sont ajoutées par code."""

    model_config = ConfigDict(str_strip_whitespace=True)

    market_landscape: str = Field(min_length=40)
    portfolio_overview: str = Field(min_length=40)
    investment_strategy: str = Field(min_length=40)
    performance_analysis: str = Field(min_length=40)
    recommendations: list[Recommendation] = Field(min_length=1, max_length=8)
    conclusion: str = Field(min_length=40)


class ReportArtifact(BaseModel):
    """Rapport produit par le Document Writer Agent et ses métadonnées d'export."""

    report_id: str
    title: str = "Portfolio Analysis Report"
    generated_at: datetime
    language: Literal["fr", "en"] = "fr"
    portfolio_name: str | None = None
    execution_id: str | None = None
    markdown: str = ""
    markdown_path: str | None = None
    pdf_path: str | None = None
    validation_passed: bool = False
    validation_errors: list[str] = Field(default_factory=list)
    generation_errors: list[str] = Field(default_factory=list)
    export_status: Literal["complete", "partial", "failed", "skipped"] = "skipped"
    export_errors: list[str] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    cited_source_ids: list[str] = Field(default_factory=list)

    @property
    def all_errors(self) -> list[str]:
        return [
            *self.generation_errors,
            *self.validation_errors,
            *self.export_errors,
        ]


# ---------------------------------------------------------------------------
# Supervisor (décisions de routage)
# ---------------------------------------------------------------------------


class NextAction(str, Enum):
    READ_PORTFOLIO = "read_portfolio"
    SEARCH_AGENT = "search_agent"
    COMPUTE_ANALYSIS = "compute_analysis"
    WRITE_REPORT = "write_report"
    FINALIZE = "finalize"


class SupervisorDecision(BaseModel):
    """Décision structurée du Supervisor pour un tour d'orchestration."""

    model_config = ConfigDict(str_strip_whitespace=True)

    next_action: NextAction
    reason: str = Field(min_length=3, max_length=600)
    instructions: str = Field(default="", max_length=1000)

    @field_validator("next_action", mode="before")
    @classmethod
    def _normalize_action(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("instructions", mode="before")
    @classmethod
    def _none_instructions_to_empty(cls, value: object) -> object:
        return "" if value is None else value


class SupervisorBrief(BaseModel):
    """Vue compacte de l'état, seul input du Supervisor."""

    user_request: str = "Analyser le portefeuille et produire un rapport détaillé."
    search_enabled: bool = True

    portfolio_status: Literal["complete", "partial", "failed"] | None = None

    search_status: SearchStatus | None = None
    search_attempts: int = Field(default=0, ge=0)
    search_retryable: bool = False
    search_error: str | None = None

    analysis_status: Literal["complete", "failed"] | None = None
    analysis_error: str | None = None

    report_valid: bool | None = None
    report_errors: list[str] = Field(default_factory=list)
    writer_attempts: int = Field(default=0, ge=0)

    step_count: int = Field(default=0, ge=0)
    max_steps: int = Field(default=12, ge=1)
