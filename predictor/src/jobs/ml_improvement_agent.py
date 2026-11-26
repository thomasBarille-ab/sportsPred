"""Job d'amélioration autonome des modèles ML via agent Claude.

Tourne chaque lundi à 04h30 (après le retrain 03h00).
Pour chaque sport (ligue1, nba) : analyse les performances, propose et teste
une amélioration, commit sur master si le Brier challenger bat le champion.
"""

from __future__ import annotations

import structlog

from ..summaries.ml_improvement_claude import run_ml_improvement

log = structlog.get_logger()

_WORKSPACE_PATH = "/workspace"


def run_ml_improvement_agent(
    sport: str,
    model_storage_path: str,
    anthropic_api_key: str,
    github_token: str,
) -> dict:
    """Lance l'agent d'amélioration pour un sport. Retourne un dict de métriques."""
    log.info("ml_improvement_agent.start", sport=sport)
    result = run_ml_improvement(
        sport=sport,
        model_storage_path=model_storage_path,
        anthropic_api_key=anthropic_api_key,
        github_token=github_token,
        workspace_path=_WORKSPACE_PATH,
    )
    log.info(
        "ml_improvement_agent.done",
        sport=sport,
        status=result.get("status"),
        promoted=result.get("promoted"),
        commit=result.get("commit_message"),
    )
    return result
