"""Job d'ingestion : récupère les fixtures et résultats des 7 derniers jours
et des 14 prochains jours, les upserte en base.
"""

from __future__ import annotations

from datetime import date, timedelta

import structlog

from ..db import session
from ..ingestion.base import DataProvider, FixtureDTO

log = structlog.get_logger()


def _upsert_fixture(fx: FixtureDTO) -> None:
    session.execute(
        """
        INSERT INTO fixtures
          (external_id, sport, home_team_id, home_team_name,
           away_team_id, away_team_name, match_date, season,
           competition, status, home_score, away_score, round)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (external_id, sport) DO UPDATE SET
          status      = EXCLUDED.status,
          home_score  = EXCLUDED.home_score,
          away_score  = EXCLUDED.away_score,
          match_date  = EXCLUDED.match_date,
          round       = COALESCE(EXCLUDED.round, fixtures.round),
          updated_at  = NOW()
        """,
        (
            fx.external_id, fx.sport,
            fx.home_team_id, fx.home_team_name,
            fx.away_team_id, fx.away_team_name,
            fx.match_date, fx.season,
            fx.competition, fx.status,
            fx.home_score, fx.away_score,
            fx.round,
        ),
    )


def _enrich_xg_ligue1() -> int:
    """Récupère les xG Understat pour la saison en cours et met à jour les fixtures.

    Ne lève pas d'exception — un échec Understat ne bloque pas l'ingestion.
    Retourne le nombre de fixtures enrichies.
    """
    from datetime import datetime
    try:
        from ..ingestion.understat import fetch_season_xg, match_xg_to_fixtures

        current_year = datetime.now().year
        # La saison en cours commence en été : si on est avant juillet, la saison a démarré l'an dernier
        start_year = current_year if datetime.now().month >= 7 else current_year - 1

        xg_rows = fetch_season_xg(start_year)
        if not xg_rows:
            return 0

        fixtures = session.fetch_all(
            """
            SELECT id, home_team_name, away_team_name, match_date
            FROM fixtures
            WHERE sport = 'ligue1' AND home_score IS NOT NULL
              AND match_date >= %s
            """,
            (f"{start_year}-07-01",),
        )

        matches_map = match_xg_to_fixtures(xg_rows, fixtures)
        n_updated = 0
        for fixture_id, (home_xg, away_xg) in matches_map.items():
            session.execute(
                "UPDATE fixtures SET home_xg = %s, away_xg = %s WHERE id = %s AND (home_xg IS NULL OR away_xg IS NULL)",
                (home_xg, away_xg, fixture_id),
            )
            n_updated += 1

        log.info("ingest.xg_enriched", n_updated=n_updated, season=f"{start_year}-{start_year + 1}")
        return n_updated

    except Exception as exc:
        log.warning("ingest.xg_failed", error=str(exc), hint="Understat peut être inaccessible")
        return 0


def run_ingest(provider: DataProvider, sport: str, days_ahead: int = 14) -> dict:
    today = date.today()
    from_date = today - timedelta(days=7)
    to_date   = today + timedelta(days=days_ahead)

    log.info(
        "ingest.start",
        sport=sport,
        fenêtre=f"{from_date} → {to_date}",
        passé_jours=7,
        futur_jours=days_ahead,
    )
    n_upcoming = n_results = 0

    try:
        upcoming = provider.fetch_upcoming_fixtures(from_date, to_date)
        for fx in upcoming:
            _upsert_fixture(fx)
        n_upcoming = len(upcoming)
        log.info(
            "ingest.matchs_à_venir",
            sport=sport,
            upsertés=n_upcoming,
            note="fixtures créées ou mises à jour (statut, scores)",
        )

        results = provider.fetch_recent_results(from_date, today)
        n_nouveaux_résultats = 0
        for r in results:
            session.execute(
                """
                UPDATE fixtures
                SET status = 'FINISHED', home_score = %s, away_score = %s, updated_at = NOW()
                WHERE external_id = %s AND sport = %s
                """,
                (r.home_score, r.away_score, r.external_id, r.sport),
            )
            fixture = session.fetch_one(
                "SELECT id FROM fixtures WHERE external_id = %s AND sport = %s",
                (r.external_id, r.sport),
            )
            # Fallback : l'external_id ne matche pas (swap apf_ ↔ tsdb_ entre deux ingestions)
            if not fixture and r.home_team_name and r.away_team_name and r.match_date:
                fixture = session.fetch_one(
                    """
                    SELECT id FROM fixtures
                    WHERE sport = %s
                      AND home_team_name = %s AND away_team_name = %s
                      AND match_date::date = %s
                    """,
                    (r.sport, r.home_team_name, r.away_team_name, r.match_date.date()),
                )
                if fixture:
                    session.execute(
                        """
                        UPDATE fixtures
                        SET status = 'FINISHED', home_score = %s, away_score = %s, updated_at = NOW()
                        WHERE id = %s
                        """,
                        (r.home_score, r.away_score, fixture["id"]),
                    )
                    log.info(
                        "ingest.fallback_par_équipes",
                        sport=r.sport,
                        match=f"{r.home_team_name} vs {r.away_team_name}",
                    )
            if not fixture:
                continue
            from ..scoring.metrics import outcome_from_scores
            outcome = outcome_from_scores(r.home_score, r.away_score, sport)
            session.execute(
                """
                INSERT INTO results (fixture_id, home_score, away_score, actual_outcome)
                VALUES (%s,%s,%s,%s)
                ON CONFLICT (fixture_id) DO NOTHING
                """,
                (fixture["id"], r.home_score, r.away_score, outcome),
            )
            n_nouveaux_résultats += 1
            log.info(
                "ingest.résultat_enregistré",
                external_id=r.external_id,
                score=f"{r.home_score}-{r.away_score}",
                issue=outcome,
            )
        n_results = len(results)
        log.info(
            "ingest.résultats_récents",
            sport=sport,
            résultats_API=n_results,
            nouveaux_en_base=n_nouveaux_résultats,
        )

    except Exception as exc:
        import httpx
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403):
            log.error("ingest.auth_error", sport=sport, status=exc.response.status_code,
                      hint="Vérifie la clé API dans les variables d'environnement")
        else:
            log.error("ingest.error", sport=sport, error=str(exc))
        raise

    n_xg = 0
    if sport == "ligue1":
        n_xg = _enrich_xg_ligue1()

    return {"upcoming": n_upcoming, "results": n_results, "xg_updated": n_xg}


def run_france_nt_ingest_and_lineups(provider, sport: str = "france_nt") -> dict:
    """Ingestion France NT + rattrapage scores TSDB + lineups."""
    from ..ingestion.france_nt import FranceNTProvider
    from ..scoring.metrics import outcome_from_scores
    from .france_nt_backfill import _upsert_lineup

    result = run_ingest(provider, sport, days_ahead=90)

    if not isinstance(provider, FranceNTProvider):
        return result

    # Rattrapage : matchs SCHEDULED dont la date est passée → lookup TSDB par ID
    stale = session.fetch_all(
        """
        SELECT id, external_id, home_team_name, away_team_name
        FROM fixtures
        WHERE sport = 'france_nt'
          AND status = 'SCHEDULED'
          AND match_date < NOW() - INTERVAL '2 hours'
          AND external_id LIKE 'tsdb_%'
        ORDER BY match_date DESC
        LIMIT 10
        """,
    )
    n_backfilled = 0
    for row in stale:
        event_id = row["external_id"].removeprefix("tsdb_")
        dto = provider._tsdb.lookup_event(event_id)
        if dto is None or dto.status != "FINISHED" or dto.home_score is None:
            continue
        session.execute(
            """
            UPDATE fixtures
            SET status = 'FINISHED', home_score = %s, away_score = %s, updated_at = NOW()
            WHERE id = %s
            """,
            (dto.home_score, dto.away_score, row["id"]),
        )
        outcome = outcome_from_scores(dto.home_score, dto.away_score, sport)
        session.execute(
            """
            INSERT INTO results (fixture_id, home_score, away_score, actual_outcome)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (fixture_id) DO NOTHING
            """,
            (row["id"], dto.home_score, dto.away_score, outcome),
        )
        n_backfilled += 1
        log.info(
            "ingest.france_nt_tsdb_backfill",
            match=f"{row['home_team_name']} vs {row['away_team_name']}",
            score=f"{dto.home_score}-{dto.away_score}",
        )
    if n_backfilled:
        log.info("ingest.france_nt_tsdb_results_backfilled", n=n_backfilled)
    result["tsdb_results_backfilled"] = n_backfilled

    missing = session.fetch_all(
        """
        SELECT f.id, f.external_id
        FROM fixtures f
        WHERE f.sport = 'france_nt'
          AND f.home_score IS NOT NULL
          AND f.updated_at >= NOW() - INTERVAL '8 days'
          AND NOT EXISTS (
            SELECT 1 FROM france_nt_lineups l WHERE l.fixture_id = f.id
          )
        ORDER BY f.match_date DESC
        LIMIT 5
        """,
    )

    n_lineups = 0
    for row in missing:
        try:
            raw = provider.fetch_lineups(row["external_id"])
            if raw:
                _upsert_lineup(row["id"], raw)
                n_lineups += 1
        except Exception as exc:
            log.warning("ingest.france_nt_lineup_error", external_id=row["external_id"], error=str(exc))

    if n_lineups:
        log.info("ingest.france_nt_lineups_updated", n=n_lineups)
    result["lineups_updated"] = n_lineups
    return result


def run_historical_ingest(provider: DataProvider, sport: str, seasons: list[str]) -> int:
    """Chargement initial de l'historique pour une liste de saisons."""
    total = 0
    for season in seasons:
        log.info("ingest.historical", sport=sport, season=season)
        try:
            fixtures = provider.fetch_season_fixtures(season)
        except Exception as exc:
            import httpx as _httpx
            if isinstance(exc, _httpx.HTTPStatusError) and exc.response.status_code in (401, 403):
                log.error("ingest.historical_auth_error", sport=sport, season=season,
                          status=exc.response.status_code,
                          hint="Vérifie la clé API dans les variables d'environnement")
            else:
                # 403 peut aussi signifier saison non accessible sur le tier actuel
                log.warning("ingest.historical_skip", sport=sport, season=season, reason=str(exc))
            continue
        for fx in fixtures:
            _upsert_fixture(fx)
            if fx.home_score is not None:
                from ..scoring.metrics import outcome_from_scores
                outcome = outcome_from_scores(fx.home_score, fx.away_score, sport)
                f = session.fetch_one(
                    "SELECT id FROM fixtures WHERE external_id = %s AND sport = %s",
                    (fx.external_id, sport),
                )
                if f:
                    session.execute(
                        """
                        INSERT INTO results (fixture_id, home_score, away_score, actual_outcome)
                        VALUES (%s,%s,%s,%s)
                        ON CONFLICT (fixture_id) DO NOTHING
                        """,
                        (f["id"], fx.home_score, fx.away_score, outcome),
                    )
        total += len(fixtures)
        log.info("ingest.historical_done", sport=sport, season=season, count=len(fixtures))
    return total
