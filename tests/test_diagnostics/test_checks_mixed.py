"""Tests pour les diagnostics des modèles mixtes (Phase 19).

Vérifie que les diagnostics se déclenchent correctement sur des cas construits
et ne produisent pas de faux positifs sur des modèles sains.
"""
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from app.diagnostics.checks_mixed import (
    check_group_structure,
    check_mixed_convergence,
    check_singular_fit,
    run_all_mixed_diagnostics,
)
from app.diagnostics.models import Severity


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def healthy_mixed_data():
    """Données pour un modèle mixte sain (20 groupes, 10 obs chacun)."""
    np.random.seed(42)
    n_groups = 20
    obs_per_group = 10
    n = n_groups * obs_per_group

    group = np.repeat(np.arange(n_groups), obs_per_group)
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    u_group = np.repeat(np.random.randn(n_groups) * 1.0, obs_per_group)
    epsilon = np.random.randn(n) * 0.5
    y = 2.0 + 0.5 * x1 + 0.3 * x2 + u_group + epsilon

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "group": group})


@pytest.fixture
def few_groups_data():
    """Données avec très peu de groupes (3 groupes)."""
    np.random.seed(42)
    n_groups = 3
    obs_per_group = 20
    n = n_groups * obs_per_group

    group = np.repeat(np.arange(n_groups), obs_per_group)
    x1 = np.random.randn(n)
    y = 2.0 + 0.5 * x1 + np.random.randn(n) * 0.5

    return pd.DataFrame({"y": y, "x1": x1, "group": group})


@pytest.fixture
def groups_size_one_data():
    """Données avec des groupes de taille 1."""
    np.random.seed(42)
    n = 50

    # 10 groupes de taille 4 + 10 groupes de taille 1
    group = np.concatenate([
        np.repeat(np.arange(10), 4),
        np.arange(10, 20),  # Groupes de taille 1
    ])
    x1 = np.random.randn(n)
    y = 2.0 + 0.5 * x1 + np.random.randn(n) * 0.5

    return pd.DataFrame({"y": y, "x1": x1, "group": group})


# ============================================================================
# Tests : check_mixed_convergence
# ============================================================================


class TestCheckMixedConvergence:
    def test_no_finding_on_converged_model(self, healthy_mixed_data):
        """Un modèle convergé ne doit pas déclencher de diagnostic."""
        model = smf.mixedlm(
            "y ~ x1 + x2", data=healthy_mixed_data, groups=healthy_mixed_data["group"]
        )
        result = model.fit(reml=True, disp=False)

        findings = check_mixed_convergence(result)
        assert len(findings) == 0

    def test_finding_on_non_converged_model(self):
        """Un modèle non convergé doit déclencher NONCONVERGENCE."""
        # Simuler un résultat non convergé
        class FakeResult:
            converged = False

        findings = check_mixed_convergence(FakeResult())
        assert len(findings) == 1
        assert findings[0].code == "NONCONVERGENCE"
        assert findings[0].severity == Severity.CERTAIN_ISSUE


# ============================================================================
# Tests : check_singular_fit
# ============================================================================


class TestCheckSingularFit:
    def test_no_finding_on_healthy_model(self, healthy_mixed_data):
        """Un modèle sain ne doit pas déclencher SINGULAR_FIT."""
        model = smf.mixedlm(
            "y ~ x1 + x2", data=healthy_mixed_data, groups=healthy_mixed_data["group"]
        )
        result = model.fit(reml=True, disp=False)

        findings = check_singular_fit(result)
        # Filtrer pour ne garder que les SINGULAR_FIT de sévérité PROBABLE_ISSUE
        singular_findings = [
            f for f in findings
            if f.code == "SINGULAR_FIT" and f.severity == Severity.PROBABLE_ISSUE
        ]
        assert len(singular_findings) == 0

    def test_finding_on_singular_model(self):
        """Un modèle singulier doit déclencher SINGULAR_FIT."""
        # Simuler un résultat avec variance quasi-nulle
        class FakeResult:
            converged = True
            cov_re = pd.DataFrame([[1e-8]], columns=["group"], index=["group"])

        findings = check_singular_fit(FakeResult())
        singular_findings = [f for f in findings if f.code == "SINGULAR_FIT"]
        assert len(singular_findings) >= 1
        assert any(f.severity == Severity.PROBABLE_ISSUE for f in singular_findings)


# ============================================================================
# Tests : check_group_structure
# ============================================================================


class TestCheckGroupStructure:
    def test_no_finding_on_healthy_structure(self, healthy_mixed_data):
        """Une structure saine (20 groupes, 10 obs chacun) ne doit pas déclencher de diagnostic."""
        findings = check_group_structure(healthy_mixed_data, "group")
        assert len(findings) == 0

    def test_finding_on_few_groups(self, few_groups_data):
        """Peu de groupes (< 5) doit déclencher SMALL_GROUP_SIZE."""
        findings = check_group_structure(few_groups_data, "group")
        small_group_findings = [f for f in findings if f.code == "SMALL_GROUP_SIZE"]
        assert len(small_group_findings) >= 1
        assert any(f.severity == Severity.WARNING for f in small_group_findings)

    def test_finding_on_groups_size_one(self, groups_size_one_data):
        """Des groupes de taille 1 doivent déclencher GROUP_SIZE_ONE."""
        findings = check_group_structure(groups_size_one_data, "group")
        size_one_findings = [f for f in findings if f.code == "GROUP_SIZE_ONE"]
        assert len(size_one_findings) == 1
        assert size_one_findings[0].severity == Severity.PROBABLE_ISSUE
        assert size_one_findings[0].details["n_groups_size_one"] == 10

    def test_finding_on_missing_group_var(self, healthy_mixed_data):
        """Une variable de groupe manquante doit déclencher SMALL_GROUP_SIZE."""
        findings = check_group_structure(healthy_mixed_data, "nonexistent")
        assert len(findings) == 1
        assert findings[0].code == "SMALL_GROUP_SIZE"
        assert findings[0].severity == Severity.CERTAIN_ISSUE


# ============================================================================
# Tests : run_all_mixed_diagnostics
# ============================================================================


class TestRunAllMixedDiagnostics:
    def test_combined_diagnostics_on_healthy_model(self, healthy_mixed_data):
        """Un modèle sain ne doit déclencher aucun diagnostic."""
        model = smf.mixedlm(
            "y ~ x1 + x2", data=healthy_mixed_data, groups=healthy_mixed_data["group"]
        )
        result = model.fit(reml=True, disp=False)

        findings = run_all_mixed_diagnostics(
            result, df=healthy_mixed_data, group_var="group"
        )
        assert len(findings) == 0

    def test_combined_diagnostics_on_problematic_model(self, few_groups_data):
        """Un modèle avec peu de groupes doit déclencher SMALL_GROUP_SIZE."""
        model = smf.mixedlm(
            "y ~ x1", data=few_groups_data, groups=few_groups_data["group"]
        )
        result = model.fit(reml=True, disp=False)

        findings = run_all_mixed_diagnostics(
            result, df=few_groups_data, group_var="group"
        )
        # Au moins un diagnostic SMALL_GROUP_SIZE
        assert any(f.code == "SMALL_GROUP_SIZE" for f in findings)