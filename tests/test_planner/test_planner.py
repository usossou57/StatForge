"""Tests pour le planner d'analyse."""

from unittest.mock import MagicMock

import pytest

from app.agent.llm_provider import LLMResponse
from app.data.models import DataDictionary, Variable
from app.planner.models import AnalysisPlan
from app.planner.planner import build_analysis_plan, needs_clarification


@pytest.fixture
def sample_data_dictionary() -> DataDictionary:
    """Crée un DataDictionary de test."""
    return DataDictionary(
        dataset_name="test_dataset",
        n_rows=100,
        n_columns=5,
        variables={
            "age": Variable(name="age", dtype="numeric", semantic_type="continuous"),
            "income": Variable(
                name="income", dtype="numeric", semantic_type="continuous"
            ),
            "gender": Variable(
                name="gender",
                dtype="categorical",
                semantic_type="binary",
                levels=["M", "F"],
            ),
            "education": Variable(
                name="education",
                dtype="categorical",
                semantic_type="ordinal",
                levels=["High School", "Bachelor", "Master", "PhD"],
            ),
            "satisfaction": Variable(
                name="satisfaction",
                dtype="categorical",
                semantic_type="ordinal",
                levels=["Low", "Medium", "High"],
            ),
        },
        source_path="/fake/path.csv",
        file_hash="abc123",
    )


def test_analysis_plan_creation() -> None:
    """Teste la création d'un AnalysisPlan."""
    plan = AnalysisPlan(
        research_question="Quel est l'effet de X sur Y ?",
        outcome_variable="Y",
        predictor_variables=["X", "Z"],
        study_design="predictive",
        proposed_method="linear_regression",
        reference_category=None,
        assumptions_to_check=["Linéarité", "Normalité"],
        rationale="Y est numérique continu.",
        confidence="high",
    )

    assert plan.research_question == "Quel est l'effet de X sur Y ?"
    assert plan.outcome_variable == "Y"
    assert plan.proposed_method == "linear_regression"
    assert plan.confidence == "high"


def test_needs_clarification_low_confidence() -> None:
    """Teste que needs_clarification retourne True pour confidence='low'."""
    plan = AnalysisPlan(
        research_question="Question ambiguë",
        outcome_variable="Y",
        predictor_variables=["X"],
        study_design="associative",
        proposed_method="linear_regression",
        assumptions_to_check=[],
        rationale="Pas clair.",
        confidence="low",
    )

    assert needs_clarification(plan) is True


def test_needs_clarification_high_confidence() -> None:
    """Teste que needs_clarification retourne False pour confidence='high'."""
    plan = AnalysisPlan(
        research_question="Question claire",
        outcome_variable="Y",
        predictor_variables=["X"],
        study_design="predictive",
        proposed_method="linear_regression",
        assumptions_to_check=["Linéarité"],
        rationale="Clair.",
        confidence="high",
    )

    assert needs_clarification(plan) is False


def test_build_analysis_plan_with_mock_llm(
    sample_data_dictionary: DataDictionary,
) -> None:
    """Teste build_analysis_plan avec un mock de LLM."""
    mock_llm = MagicMock()

    # Mock : le LLM retourne un plan structuré valide
    mock_plan = AnalysisPlan(
        research_question="Quel est l'effet de l'âge sur le revenu ?",
        outcome_variable="income",
        predictor_variables=["age", "education"],
        study_design="predictive",
        proposed_method="linear_regression",
        reference_category=None,
        assumptions_to_check=["Linéarité", "Normalité des résidus", "Homoscédasticité"],
        rationale="income est numérique continu, une régression linéaire est appropriée.",
        confidence="high",
    )

    mock_llm.complete.return_value = LLMResponse(
        text=None,
        structured_output=mock_plan,
    )

    plan = build_analysis_plan(
        question="Quel est l'effet de l'âge sur le revenu ?",
        data_dictionary=sample_data_dictionary,
        llm=mock_llm,
    )

    assert plan.outcome_variable == "income"
    assert plan.proposed_method == "linear_regression"
    assert plan.confidence == "high"


def test_build_analysis_plan_with_json_text(
    sample_data_dictionary: DataDictionary,
) -> None:
    """Teste build_analysis_plan quand le LLM retourne du JSON texte."""
    mock_llm = MagicMock()

    # Mock : le LLM retourne du JSON texte
    json_text = """{
        "research_question": "Test",
        "outcome_variable": "age",
        "predictor_variables": ["income"],
        "study_design": "associative",
        "proposed_method": "linear_regression",
        "reference_category": null,
        "assumptions_to_check": ["Linéarité"],
        "rationale": "Test rationale",
        "confidence": "medium"
    }"""

    mock_llm.complete.return_value = LLMResponse(
        text=json_text,
        structured_output=None,
    )

    plan = build_analysis_plan(
        question="Test",
        data_dictionary=sample_data_dictionary,
        llm=mock_llm,
    )

    assert plan.outcome_variable == "age"
    assert plan.confidence == "medium"


def test_build_analysis_plan_invalid_json(
    sample_data_dictionary: DataDictionary,
) -> None:
    """Teste que build_analysis_plan lève une erreur sur JSON invalide."""
    mock_llm = MagicMock()

    # Mock : le LLM retourne du texte invalide
    mock_llm.complete.return_value = LLMResponse(
        text="Ce n'est pas du JSON valide",
        structured_output=None,
    )

    with pytest.raises(ValueError, match="plan d'analyse valide"):
        build_analysis_plan(
            question="Test",
            data_dictionary=sample_data_dictionary,
            llm=mock_llm,
        )


def test_build_analysis_plan_no_response(
    sample_data_dictionary: DataDictionary,
) -> None:
    """Teste que build_analysis_plan lève une erreur si le LLM ne retourne rien."""
    mock_llm = MagicMock()

    # Mock : le LLM ne retourne rien
    mock_llm.complete.return_value = LLMResponse(
        text=None,
        structured_output=None,
    )

    with pytest.raises(ValueError, match="ni texte ni output structuré"):
        build_analysis_plan(
            question="Test",
            data_dictionary=sample_data_dictionary,
            llm=mock_llm,
        )


def test_planner_rejects_method_outside_filtered_catalog(sample_data_dictionary: DataDictionary) -> None:
    """T27.3: ne jamais choisir une méthode absente du catalogue filtré."""
    mock_llm = MagicMock()
    # Le LLM choisit une méthode hors catalogue (ex: cox_ph n'est pas compatible ici)
    mock_llm.complete.side_effect = [
        LLMResponse(text='{"method_id":"cox_ph","confidence":"high","reason":"test"}', structured_output=None),
        LLMResponse(
            text=None,
            structured_output=AnalysisPlan(
                research_question="Test",
                outcome_variable="income",
                predictor_variables=["age"],
                study_design="predictive",
                proposed_method="cox_ph",
                reference_category=None,
                assumptions_to_check=["PH"],
                rationale="test",
                confidence="high",
            ),
        ),
    ]

    with pytest.raises(Exception, match="hors catalogue filtré|inconnue"):
        build_analysis_plan(
            question="Quel est l'effet de l'âge sur le revenu ?",
            data_dictionary=sample_data_dictionary,
            llm=mock_llm,
        )


def test_research_questions_fixture_covers_all_families() -> None:
    """T27.3: 40 questions réelles couvrant toutes les familles."""
    import json
    from pathlib import Path

    from app.statistics.registry import list_methods

    fixture = Path(__file__).parent.parent / "fixtures" / "research_questions.json"
    questions = json.loads(fixture.read_text(encoding="utf-8"))
    assert len(questions) == 40

    families_in_registry = {s.family for s in list_methods()}
    families_in_questions = {q["expected_family"] for q in questions}
    assert families_in_registry <= families_in_questions

    method_ids = {s.method_id for s in list_methods()}
    family_by_method = {s.method_id: s.family for s in list_methods()}
    for q in questions:
        assert q["expected_method"] in method_ids, q
        assert q["question"]
        assert q["expected_outcome"]
        assert q["expected_design"] in {"cross_sectional", "comparative", "associative", "predictive"}
        assert family_by_method[q["expected_method"]] == q["expected_family"], q


def _make_llm(step1_json: dict, step2_plan: dict | None = None):
    """LLM factice: étape 1 (JSON) puis étape 2 (JSON plan)."""
    llm = MagicMock()
    responses = [LLMResponse(text=json_dumps(step1_json), structured_output=None)]
    if step2_plan is not None:
        responses.append(LLMResponse(text=json_dumps(step2_plan), structured_output=None))
    llm.complete.side_effect = responses
    return llm


def json_dumps(obj: dict) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False)


def test_step1_low_confidence_not_raised_by_step2(sample_data_dictionary: DataDictionary) -> None:
    llm = _make_llm(
        {"method_id": "t_test", "confidence": "low", "reason": "Question ambiguë"},
        {
            "research_question": "Comparer income selon gender",
            "outcome_variable": "income",
            "predictor_variables": ["gender"],
            "study_design": "comparative",
            "proposed_method": "t_test",
            "reference_category": None,
            "assumptions_to_check": ["Normalité"],
            "rationale": "Comparaison de moyennes",
            "confidence": "high",
        },
    )
    plan = build_analysis_plan("Comparer income selon gender", sample_data_dictionary, llm)
    assert plan.confidence == "low"
    assert needs_clarification(plan) is True
    assert "ambigu" in plan.rationale.lower() or "clarification" in plan.rationale.lower()


def test_normalizes_run_prefix_method_id(sample_data_dictionary: DataDictionary) -> None:
    llm = _make_llm(
        {"method_id": "run_linear_regression", "confidence": "high", "reason": "ok"},
        {
            "research_question": "Prédire income",
            "outcome_variable": "income",
            "predictor_variables": ["age"],
            "study_design": "predictive",
            "proposed_method": "run_linear_regression",
            "reference_category": None,
            "assumptions_to_check": ["Linéarité"],
            "rationale": "Régression",
            "confidence": "high",
        },
    )
    plan = build_analysis_plan("Prédire income avec age", sample_data_dictionary, llm)
    assert plan.proposed_method == "linear_regression"


def test_paired_comparison_prefers_paired_test() -> None:
    dd = DataDictionary(
        dataset_name="d", n_rows=50, n_columns=2,
        variables={
            "score_avant": Variable(name="score_avant", dtype="numeric", semantic_type="continuous"),
            "score_apres": Variable(name="score_apres", dtype="numeric", semantic_type="continuous"),
        },
        source_path="/f.csv", file_hash="h",
    )
    llm = _make_llm(
        {"method_id": "paired_t_test", "confidence": "high", "reason": "Mesures appariées avant/après"},
        {
            "research_question": "Comparer score_avant et score_apres",
            "outcome_variable": "score_apres",
            "predictor_variables": ["score_avant"],
            "study_design": "comparative",
            "proposed_method": "paired_t_test",
            "reference_category": None,
            "assumptions_to_check": ["Normalité des différences"],
            "rationale": "Mesures appariées",
            "confidence": "high",
        },
    )
    plan = build_analysis_plan("Comparer le score avant et après la formation chez les mêmes sujets", dd, llm)
    assert plan.proposed_method == "paired_t_test"


def test_ambiguous_question_can_be_low_confidence(sample_data_dictionary: DataDictionary) -> None:
    llm = _make_llm({"method_id": "linear_regression", "confidence": "low", "reason": "Question ambiguë, variables/rôles incertains"})
    # pas d'étape 2 si direct plan absent mais low confidence doit être conservé via chemin normal
    # on force étape 2
    llm.complete.side_effect = [
        LLMResponse(text=json_dumps({"method_id": "linear_regression", "confidence": "low", "reason": "Question ambiguë"}), structured_output=None),
        LLMResponse(text=json_dumps({
            "research_question": "Relation ?",
            "outcome_variable": "income",
            "predictor_variables": ["age"],
            "study_design": "associative",
            "proposed_method": "linear_regression",
            "reference_category": None,
            "assumptions_to_check": ["Linéarité"],
            "rationale": "Incertain",
            "confidence": "medium",
        }), structured_output=None),
    ]
    plan = build_analysis_plan("Y a-t-il un lien ?", sample_data_dictionary, llm)
    assert plan.confidence == "low"
    assert needs_clarification(plan) is True


def test_survival_word_alone_does_not_force_survival_without_evidence(sample_data_dictionary: DataDictionary) -> None:
    # question mentionne décès mais pas de temps/événement ni intention survie explicite; planner doit rester prudent
    llm = _make_llm(
        {"method_id": "kaplan_meier", "confidence": "high", "reason": "décès"},
        {
            "research_question": "décès et age",
            "outcome_variable": "income",
            "predictor_variables": ["age"],
            "study_design": "associative",
            "proposed_method": "kaplan_meier",
            "reference_category": None,
            "assumptions_to_check": ["Censure"],
            "rationale": "décès",
            "confidence": "high",
        },
    )
    # Soit la méthode est hors catalogue filtré (garde-fou), soit le plan est marqué low confidence.
    from app.errors import InvalidMethodInputError
    try:
        plan = build_analysis_plan("Le décès est-il lié à l'âge ?", sample_data_dictionary, llm)
    except InvalidMethodInputError as e:
        assert "catalogue filtré" in str(e).lower() or "hors catalogue" in str(e).lower()
        return
    assert plan.confidence == "low"
    assert "survie" in plan.rationale.lower() or "temps" in plan.rationale.lower()


def test_paired_proportions_mcnemar_unavailable_downgrades() -> None:
    dd = DataDictionary(
        dataset_name="d", n_rows=100, n_columns=2,
        variables={
            "avant": Variable(name="avant", dtype="categorical", semantic_type="binary", levels=["Oui","Non"]),
            "apres": Variable(name="apres", dtype="categorical", semantic_type="binary", levels=["Oui","Non"]),
        },
        source_path="/f.csv", file_hash="h",
    )
    llm = _make_llm(
        {"method_id": "chi_square", "confidence": "high", "reason": "comparaison proportions"},
        {
            "research_question": "Comparer proportions avant/après",
            "outcome_variable": "apres",
            "predictor_variables": ["avant"],
            "study_design": "comparative",
            "proposed_method": "chi_square",
            "reference_category": None,
            "assumptions_to_check": ["Effectifs attendus"],
            "rationale": "Comparaison de proportions",
            "confidence": "high",
        },
    )
    plan = build_analysis_plan("Les proportions de réussite ont-elles changé avant et après chez les mêmes sujets ?", dd, llm)
    assert plan.confidence == "low"
    assert "mcnemar" in plan.rationale.lower() or "appari" in plan.rationale.lower()


def test_year_mention_does_not_force_timeseries() -> None:
    dd = DataDictionary(
        dataset_name="d", n_rows=200, n_columns=3,
        variables={
            "income": Variable(name="income", dtype="numeric", semantic_type="continuous"),
            "age": Variable(name="age", dtype="numeric", semantic_type="continuous"),
            "year": Variable(name="year", dtype="numeric", semantic_type="continuous"),
        },
        source_path="/f.csv", file_hash="h",
    )
    llm = _make_llm(
        {"method_id": "arima", "confidence": "high", "reason": "année mentionnée"},
        {
            "research_question": "income et age en 2020",
            "outcome_variable": "income",
            "predictor_variables": ["age"],
            "study_design": "associative",
            "proposed_method": "arima",
            "reference_category": None,
            "assumptions_to_check": ["Stationnarité"],
            "rationale": "année",
            "confidence": "high",
        },
    )
    plan = build_analysis_plan("Quel est le lien entre age et income en 2020 ?", dd, llm)
    assert plan.confidence == "low"
    assert "temporelle" in plan.rationale.lower() or "série" in plan.rationale.lower()
