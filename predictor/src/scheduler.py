"""Scheduler APScheduler — orchestre tous les jobs.

Planification UTC :
  06:00 — ingestion Ligue 1 + NBA
  06:30 — ingestion des cotes (The Odds API)
  07:00 — génération des prédictions (+ explications Claude)
  08:00 — évaluation des prédictions (résultats connus)
  09:00 — analyse agent Claude (tool use, patterns d'échec)
  10:00 — résumé Ollama
  18:00 — agent de contexte pré-match (météo + blessures, J-1)
  03:00 lundi — réentraînement Ligue 1 + NBA
  04:30 lundi — agent ML amélioration autonome (post-retrain, Ligue1 + NBA)
  01/01 03:00 — backfill cotes historiques (idempotent, déclenchable manuellement)
"""

from __future__ import annotations

import json
import traceback
from datetime import UTC, date, datetime

import structlog
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from .config import Settings
from .db import session
from .ingestion.balldontlie import BallDontLieProvider
from .ingestion.football_data import FootballDataProvider
from .ingestion.france_nt import FranceNTProvider
from .jobs import evaluate, ingest, predict, retrain
from .jobs.agent_analysis import run_agent_analysis_job
from .jobs.ml_improvement_agent import run_ml_improvement_agent
from .jobs.bet_simulation import run_bet_simulation
from .jobs.context_agent import run_context_agent
from .jobs.llm_agent_evaluate import run_llm_agent_evaluate
from .jobs.llm_agent_predict import run_llm_agent_predict
from .jobs.odds_backfill import run_odds_backfill
from .jobs.odds_ingest import run_odds_ingest
from .jobs.predict_markets import run_predict_markets
from .llm_client import get_metrics as get_llm_metrics
from .llm_client import reset_metrics as reset_llm_metrics
from .log_capture import capture_steps
from .summaries.claude import generate_summary as generate_summary_claude

log = structlog.get_logger()


def _log_job(job_name: str, sport: str | None, fn, *args, **kwargs) -> None:
    """Wrapper qui log chaque job dans agent_logs et capture les étapes détaillées."""
    started = datetime.now(UTC)
    log_id = session.execute_returning(
        """
        INSERT INTO agent_logs (job_name, sport, started_at, status)
        VALUES (%s,%s,%s,'running') RETURNING id
        """,
        (job_name, sport, started),
    )
    reset_llm_metrics()
    with capture_steps() as steps:
        try:
            result = fn(*args, **kwargs)
            finished = datetime.now(UTC)
            duration = (finished - started).total_seconds()
            records = None
            if isinstance(result, dict):
                records = result.get("upcoming") or result.get("n_scored") or result.get("n_predicted")
            elif isinstance(result, int):
                records = result

            llm = get_llm_metrics()
            session.execute(
                """
                UPDATE agent_logs
                SET status = 'success', finished_at = %s, duration_seconds = %s,
                    records_processed = %s, details = %s,
                    llm_tokens_input = %s, llm_tokens_output = %s,
                    llm_cost_usd = %s, llm_latency_ms = %s
                WHERE id = %s
                """,
                (
                    finished, duration, records, json.dumps({"steps": steps}),
                    llm["tokens_input"] or None,
                    llm["tokens_output"] or None,
                    round(llm["cost_usd"], 6) if llm["cost_usd"] else None,
                    llm["latency_ms"] or None,
                    log_id,
                ),
            )
            log.info("job.success", job=job_name, sport=sport, duration=round(duration, 1))
        except Exception as exc:
            finished = datetime.now(UTC)
            duration = (finished - started).total_seconds()
            err = traceback.format_exc()
            llm = get_llm_metrics()
            session.execute(
                """
                UPDATE agent_logs
                SET status = 'failed', finished_at = %s, duration_seconds = %s,
                    error_message = %s, details = %s,
                    llm_tokens_input = %s, llm_tokens_output = %s,
                    llm_cost_usd = %s, llm_latency_ms = %s
                WHERE id = %s
                """,
                (
                    finished, duration, err[:4000], json.dumps({"steps": steps}),
                    llm["tokens_input"] or None,
                    llm["tokens_output"] or None,
                    round(llm["cost_usd"], 6) if llm["cost_usd"] else None,
                    llm["latency_ms"] or None,
                    log_id,
                ),
            )
            log.error("job.failed", job=job_name, sport=sport, error=str(exc))


def _build_metrics_snapshot() -> dict:
    """Agrège les métriques des 7 derniers jours pour le résumé Ollama.

    Omet les sports sans prédiction évaluée (pas de conversion None → 0).
    """
    rows = session.fetch_all(
        """
        SELECT f.sport,
               COUNT(ps.id)                          AS n_predictions,
               AVG(ps.brier_score)                   AS avg_brier,
               AVG(ps.log_loss)                      AS avg_logloss,
               AVG(ps.is_correct::int::float)         AS accuracy
        FROM fixtures f
        JOIN predictions p  ON p.fixture_id = f.id
        JOIN prediction_scores ps ON ps.prediction_id = p.id
        WHERE f.match_date >= NOW() - INTERVAL '7 days'
        GROUP BY f.sport
        HAVING COUNT(ps.id) > 0
        """,
    )
    result = {}
    for r in rows:
        result[r["sport"]] = {
            k: float(v) for k, v in r.items() if k != "sport" and v is not None
        }
    return result


def _job_context_agent(cfg: Settings) -> None:
    _log_job("context_agent", None, run_context_agent, cfg.anthropic_api_key)


def _job_bet_simulation(cfg: Settings) -> None:
    _log_job("bet_simulation", None, run_bet_simulation, cfg.discord_webhook_url)


def _job_predict_markets(cfg: Settings) -> None:
    _log_job("predict_markets", "ligue1", run_predict_markets)



def _job_odds_ingest(cfg: Settings) -> None:
    _log_job("odds_ingest", None, run_odds_ingest, cfg.odds_api_key)


def _job_odds_closing(cfg: Settings) -> None:
    """Cotes de clôture à ~H-1h des matchs (proxy 13:00 UTC)."""
    _log_job("odds_closing", None, run_odds_ingest, cfg.odds_api_key, True)


def _job_odds_backfill(cfg: Settings) -> None:
    _log_job("odds_backfill", None, run_odds_backfill)


def _job_ingest(cfg: Settings) -> None:
    fd = FootballDataProvider(cfg.football_data_api_key)
    bdl = BallDontLieProvider(cfg.balldontlie_api_key)
    _log_job("ingest", "ligue1", ingest.run_ingest, fd, "ligue1")
    _log_job("ingest", "nba",    ingest.run_ingest, bdl, "nba")
    fnt = FranceNTProvider(cfg.apifootball_api_key or "", cfg.football_data_api_key)
    _log_job("ingest", "france_nt", ingest.run_france_nt_ingest_and_lineups, fnt, "france_nt")


def _job_predict(cfg: Settings) -> None:
    sports = ["ligue1", "nba", "france_nt"]
    for sport in sports:
        # france_nt : horizon 10 jours — les matchs NT arrivent 1x/mois, on prédit dès que la fixture est en DB
        horizon = 240 if sport == "france_nt" else cfg.predict_horizon_hours
        _log_job("predict", sport, predict.run_predict, sport, horizon, cfg.anthropic_api_key)


def _job_evaluate() -> None:
    for sport in ("ligue1", "nba", "france_nt"):
        _log_job("evaluate", sport, evaluate.run_evaluate, sport)
    for sport in ("ligue1", "nba"):
        _log_job("llm_agent_evaluate", sport, run_llm_agent_evaluate, sport)


def _job_llm_agent_predict(cfg: Settings) -> None:
    _log_job("llm_agent_predict", None, run_llm_agent_predict,
             cfg.agent_ollama_url, cfg.agent_ollama_model)


def _job_agent_analysis(cfg: Settings) -> None:
    _log_job("agent_analysis", None, run_agent_analysis_job, cfg.anthropic_api_key)


def _job_summary(cfg: Settings) -> None:
    metrics = _build_metrics_snapshot()
    try:
        text = generate_summary_claude(cfg.anthropic_api_key, metrics)
    except Exception as exc:
        log.error("summary.generate_failed", error=str(exc))
        return

    if text.startswith("["):
        log.warning("summary.claude_error_response", text=text[:120])
        return

    today = date.today()
    session.execute(
        """
        INSERT INTO daily_summaries (summary_date, content, metrics_snapshot)
        VALUES (%s,%s,%s)
        ON CONFLICT (summary_date) DO UPDATE SET content = EXCLUDED.content, metrics_snapshot = EXCLUDED.metrics_snapshot
        """,
        (today, text, json.dumps(metrics)),
    )
    log.info("summary.saved", date=str(today))

    _send_discord_summary(cfg.discord_webhook_url, text, today)


def _send_discord_summary(webhook_url: str, text: str, summary_date: date) -> None:
    """Publie le résumé quotidien sur Discord. Silencieux si webhook_url vide."""
    if not webhook_url:
        return
    import httpx
    content = f"**Résumé du {summary_date.strftime('%d/%m/%Y')}**\n\n{text}"
    # Discord limite à 2000 chars par message
    if len(content) > 1950:
        content = content[:1950] + "…"
    try:
        httpx.post(webhook_url, json={"content": content}, timeout=5)
        log.info("summary.discord_sent", chars=len(content))
    except Exception as exc:
        log.warning("summary.discord_error", error=str(exc))


def _job_retrain(cfg: Settings) -> None:
    sports = ["ligue1", "nba", "france_nt"]
    for sport in sports:
        _log_job("retrain", sport, retrain.run_retrain, sport, cfg.model_storage_path)


def _job_ml_improvement_agent(cfg: Settings) -> None:
    for sport in ("ligue1", "nba"):
        _log_job(
            "ml_improvement_agent", sport,
            run_ml_improvement_agent,
            sport, cfg.model_storage_path, cfg.anthropic_api_key, cfg.github_token,
        )


def _check_drift_and_retrain(cfg: Settings) -> None:
    """Déclenche un retrain anticipé si les 2 derniers rapports d'agent recommandent un retrain.

    Aussi déclenche un retrain no_odds si le rapport le plus récent recommande variant_to_test="no_odds"
    et qu'aucun challenger no_odds n'a été entraîné dans les 7 derniers jours (garde-fou : 1x/semaine max).
    """
    rows = session.fetch_all(
        """
        SELECT agent_report, summary_date
        FROM daily_summaries
        WHERE agent_report IS NOT NULL
        ORDER BY summary_date DESC
        LIMIT 2
        """
    )
    if not rows:
        return

    # ── Vérification retrain standard ──────────────────────────────────────────
    if len(rows) >= 2:
        recommended = [
            bool(r["agent_report"].get("retrain_recommended"))
            for r in rows
            if isinstance(r["agent_report"], dict)
        ]
        if len(recommended) >= 2 and all(recommended[:2]):
            log.warning(
                "drift.retrain_triggered",
                reason="2 rapports consécutifs recommandent un retrain",
            )
            _job_retrain(cfg)

    # ── Vérification retrain no_odds ───────────────────────────────────────────
    latest_report = rows[0]["agent_report"] if isinstance(rows[0]["agent_report"], dict) else {}
    if latest_report.get("variant_to_test") == "no_odds":
        no_odds_recent = session.fetch_all(
            """
            SELECT id FROM model_versions
            WHERE variant = 'no_odds'
              AND trained_at >= NOW() - INTERVAL '7 days'
            LIMIT 1
            """
        )
        if not no_odds_recent:
            log.warning(
                "drift.no_odds_retrain_triggered",
                reason="Agent recommande variant_to_test=no_odds, aucun challenger récent",
            )
            try:
                _job_retrain(cfg)
            except Exception as exc:
                log.error("drift.no_odds_retrain_failed", error=str(exc))


def start_scheduler(cfg: Settings) -> None:
    scheduler = BlockingScheduler(timezone="UTC")

    h = cfg.ingestion_hour_utc
    scheduler.add_job(
        lambda: _job_ingest(cfg),
        CronTrigger(hour=h % 24, minute=0),
        id="ingest", name="Ingestion Ligue1 + NBA",
        max_instances=1, coalesce=True,
    )
    scheduler.add_job(
        lambda: _job_odds_ingest(cfg),
        CronTrigger(hour=h % 24, minute=30),
        id="odds_ingest", name="Ingestion cotes The Odds API",
        max_instances=1, coalesce=True,
    )
    scheduler.add_job(
        lambda: _job_odds_closing(cfg),
        CronTrigger(hour=13, minute=0),
        id="odds_closing", name="Cotes de clôture (proxy H-1h)",
        max_instances=1, coalesce=True,
    )
    scheduler.add_job(
        lambda: _job_predict(cfg),
        CronTrigger(hour=(h + 1) % 24, minute=0),
        id="predict", name="Génération prédictions",
        max_instances=1, coalesce=True,
    )
    scheduler.add_job(
        lambda: _job_predict_markets(cfg),
        CronTrigger(hour=(h + 1) % 24, minute=5),
        id="predict_markets", name="Prédictions multi-markets (O/U, BTTS, DC) Ligue 1",
        max_instances=1, coalesce=True,
    )
    scheduler.add_job(
        lambda: _job_bet_simulation(cfg),
        CronTrigger(hour=(h + 1) % 24, minute=10),
        id="bet_simulation", name="Simulation de paris (EV)",
        max_instances=1, coalesce=True,
    )
    scheduler.add_job(
        _job_evaluate,
        CronTrigger(hour=(h + 2) % 24, minute=0),
        id="evaluate", name="Évaluation prédictions",
        max_instances=1, coalesce=True,
    )
    scheduler.add_job(
        lambda: _job_agent_analysis(cfg),
        CronTrigger(hour=(h + 3) % 24, minute=0),
        id="agent_analysis", name="Analyse agent Claude",
        max_instances=1, coalesce=True,
    )
    scheduler.add_job(
        lambda: _job_summary(cfg),
        CronTrigger(hour=(h + 4) % 24, minute=0),
        id="summary", name="Résumé Claude",
        max_instances=1, coalesce=True,
    )
    scheduler.add_job(
        lambda: _job_retrain(cfg),
        CronTrigger(day_of_week=cfg.retrain_weekday, hour=cfg.retrain_hour_utc, minute=0),
        id="retrain", name="Réentraînement modèles",
        max_instances=1, coalesce=True,
    )
    # ml_improvement_agent désactivé — Hermes Agent gère l'amélioration autonome depuis le host
    scheduler.add_job(
        lambda: _job_context_agent(cfg),
        CronTrigger(hour=18, minute=0),
        id="context_agent", name="Agent contexte pré-match (météo + blessures J-1)",
        max_instances=1, coalesce=True,
    )
    # llm_agent_predict désactivé — Hermes Agent gère les prédictions LLM depuis le host
    scheduler.add_job(
        lambda: _job_odds_backfill(cfg),
        CronTrigger(month=1, day=1, hour=3, minute=0),
        id="odds_backfill", name="Backfill historique cotes (one-shot manuel)",
        max_instances=1, coalesce=True,
    )
    scheduler.add_job(
        lambda: _check_drift_and_retrain(cfg),
        CronTrigger(hour=12, minute=0),
        id="drift_check", name="Vérification dérive modèle (retrain anticipé)",
        max_instances=1, coalesce=True,
    )

    from .trigger_server import start_trigger_server
    start_trigger_server(scheduler, cfg)

    log.info("scheduler.started", jobs=[j.id for j in scheduler.get_jobs()])
    scheduler.start()
