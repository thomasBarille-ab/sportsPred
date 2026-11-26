"""Agent Claude d'amélioration autonome des modèles ML.

Tourne après chaque retrain hebdomadaire. Analyse les performances actuelles,
propose et teste UNE amélioration ciblée (hyperparams, feature engineering,
architecture ou stratégie d'entraînement), puis commit sur master si le Brier
challenger bat le champion sur bootstrap CI.

Fichiers modifiables (liste blanche) :
  predictor/src/training/trainer.py
  predictor/src/features/builder.py
  predictor/src/training/champion_challenger.py
  predictor/src/jobs/retrain.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import structlog

from ..db import session
from ..llm_client import create_message

log = structlog.get_logger()

_MODEL = "claude-sonnet-4-6"
_MAX_TURNS = 30
_MAX_TOKENS = 8192

_ALLOWED_WRITE_RELPATHS: frozenset[str] = frozenset({
    "predictor/src/training/trainer.py",
    "predictor/src/features/builder.py",
    "predictor/src/training/champion_challenger.py",
    "predictor/src/jobs/retrain.py",
})


# ── Fetch context ──────────────────────────────────────────────────────────────

def _fetch_context(sport: str) -> dict:
    champion = session.fetch_one(
        """
        SELECT version, holdout_brier, holdout_logloss, holdout_accuracy,
               hyperparameters, feature_names, trained_at
        FROM model_versions
        WHERE sport = %s AND is_production = TRUE
        LIMIT 1
        """,
        (sport,),
    )
    history = session.fetch_all(
        """
        SELECT version, holdout_brier, holdout_logloss, holdout_accuracy,
               is_production, trained_at
        FROM model_versions
        WHERE sport = %s AND variant = 'standard'
        ORDER BY trained_at DESC
        LIMIT 8
        """,
        (sport,),
    )
    importances = session.fetch_all(
        """
        SELECT feature_name, importance
        FROM feature_importances
        WHERE model_version_id = (
            SELECT id FROM model_versions
            WHERE sport = %s AND is_production = TRUE
            LIMIT 1
        )
        ORDER BY importance DESC
        LIMIT 15
        """,
        (sport,),
    )
    perf = session.fetch_one(
        """
        SELECT COUNT(*)                                     AS n,
               AVG(ps.brier_score)                         AS avg_brier,
               AVG(ps.is_correct::int::float)              AS accuracy,
               AVG(ps.market_brier)                        AS avg_market_brier
        FROM prediction_scores ps
        JOIN predictions p  ON p.id  = ps.prediction_id
        JOIN fixtures f     ON f.id  = p.fixture_id
        WHERE f.sport = %s AND f.match_date >= NOW() - INTERVAL '30 days'
        """,
        (sport,),
    )
    return {
        "champion":             dict(champion)       if champion    else {},
        "history":              [dict(r) for r in history],
        "feature_importances":  [dict(r) for r in importances],
        "recent_performance":   dict(perf)           if perf        else {},
    }


# ── System prompt ──────────────────────────────────────────────────────────────

def _build_system_prompt(sport: str, ctx: dict, workspace_path: str) -> str:
    champion  = ctx.get("champion") or {}
    history   = ctx.get("history",  [])
    imps      = ctx.get("feature_importances", [])
    perf      = ctx.get("recent_performance",  {})

    brier_trend = " → ".join(
        f"{r['holdout_brier']:.4f}{'*' if r['is_production'] else ''}"
        for r in reversed(history)
    )
    top_features = "\n".join(
        f"  {r['feature_name']}: {r['importance']:.4f}"
        for r in imps[:10]
    )
    baselines = {
        "ligue1": "Brier naïf 3-classes = 0.6667",
        "nba":    "Brier naïf 2-classes = 0.2500",
    }
    allowed_files_txt = "\n".join(
        f"  {workspace_path}/{p}" for p in sorted(_ALLOWED_WRITE_RELPATHS)
    )
    hyperparams_txt = json.dumps(champion.get("hyperparameters") or {}, indent=2)
    champ_brier = champion.get("holdout_brier") or "N/A"
    champ_ll    = champion.get("holdout_logloss") or "N/A"
    champ_acc   = champion.get("holdout_accuracy") or 0
    avg_brier   = float(perf.get("avg_brier")        or 0)
    accuracy    = float(perf.get("accuracy")          or 0)
    mkt_brier   = float(perf.get("avg_market_brier")  or 0)
    n_pred      = int(perf.get("n")                   or 0)

    return f"""\
Tu es un agent ML spécialisé dans l'amélioration autonome de modèles XGBoost de prédiction sportive.
Sport cible : **{sport.upper()}**

## État du champion actuel

- Brier holdout : {champ_brier:.5f}
- Log-loss      : {champ_ll:.5f}
- Accuracy      : {champ_acc:.1%}
- Hyperparamètres :
{hyperparams_txt}
- Baseline référence : {baselines.get(sport, "")}

## Tendance Brier (8 derniers retrains, * = champion)
{brier_trend or "(aucun historique)"}

## Top 10 feature importances (champion)
{top_features or "(non disponible)"}

## Performance live (30 derniers jours, {n_pred} prédictions)
- Brier live     : {avg_brier:.4f}
- Accuracy live  : {accuracy:.1%}
- Brier marché   : {mkt_brier:.4f}

## Fichiers que tu peux modifier (liste blanche stricte)
{allowed_files_txt}

## WORKFLOW OBLIGATOIRE — respecte cet ordre

1. Lire avec **read_file** les fichiers sources pertinents pour comprendre l'état du code
2. Identifier UNE seule amélioration ciblée (hyperparams OU feature engineering OU architecture
   OU stratégie d'entraînement — jamais plusieurs à la fois)
3. Écrire la modification avec **write_file**
4. Lancer **run_retrain** pour le sport {sport}
5. Si run_retrain retourne promoted=True → **git_commit_and_push** avec un message Conventional Commits
6. Si promoted=False ou erreur → **git_restore_file** pour annuler chaque fichier modifié

## RÈGLES STRICTES

- UNE seule modification par session (pour isoler l'impact)
- Interdiction de toucher : scheduler.py, config.py, predict.py, evaluate.py, ingest.py,
  tout fichier de migration DB, Dockerfile, docker-compose
- Le commit n'est autorisé QUE si run_retrain confirme promoted=True
  (bootstrap CI 80 % — le challenger bat statistiquement le champion)
- Format du commit : feat(ml): <description impérative courte> ({sport})
- Pousser sur master uniquement

Commence par lire les fichiers sources pour comprendre l'état actuel, puis décide de ton amélioration.\
"""


# ── Tool definitions ───────────────────────────────────────────────────────────

_TOOLS: list[dict] = [
    {
        "name": "read_file",
        "description": "Lit le contenu complet d'un fichier source du projet.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Chemin absolu du fichier à lire"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": (
            "Écrit le contenu complet d'un fichier (liste blanche stricte). "
            "Utilisé pour appliquer une modification OU restaurer le contenu original."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Chemin absolu du fichier"},
                "content": {"type": "string", "description": "Contenu complet du fichier"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_retrain",
        "description": (
            "Lance le retrain complet pour un sport (champion/challenger inclus). "
            "Utilise les fichiers modifiés dans le workspace. Peut prendre 5-15 minutes. "
            "Retourne les métriques et si le challenger a été promu (promoted=True/False)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sport": {
                    "type": "string",
                    "enum": ["ligue1", "nba"],
                    "description": "Sport à réentraîner",
                },
            },
            "required": ["sport"],
        },
    },
    {
        "name": "git_status",
        "description": "Affiche les fichiers modifiés dans le workspace git (git status --short).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "git_restore_file",
        "description": (
            "Annule les modifications d'un fichier en restaurant la version HEAD "
            "(git restore). À utiliser si run_retrain n'a pas promu le challenger."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Chemin absolu du fichier à restaurer"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "git_commit_and_push",
        "description": (
            "Stage les fichiers, crée un commit Conventional Commits et push sur master. "
            "À utiliser UNIQUEMENT si run_retrain a retourné promoted=True."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Chemins absolus des fichiers modifiés à committer",
                },
                "message": {
                    "type": "string",
                    "description": "Message de commit format Conventional Commits (ex: feat(ml): tune learning_rate ligue1)",
                },
            },
            "required": ["files", "message"],
        },
    },
]


# ── Tool implementations ───────────────────────────────────────────────────────

def _resolve_relpath(abs_path: str, workspace_path: str) -> str | None:
    """Retourne le chemin relatif à workspace_path, ou None si hors whitelist."""
    ws = workspace_path.rstrip("/")
    path = abs_path
    # Supporte les deux formes : absolu avec workspace_path ou déjà relatif
    if path.startswith(ws + "/"):
        rel = path[len(ws) + 1:]
    else:
        rel = path.lstrip("/")
    return rel if rel in _ALLOWED_WRITE_RELPATHS else None


def _tool_read_file(path: str, workspace_path: str) -> str:
    ws = workspace_path.rstrip("/")
    allowed_prefixes = [ws + "/", "/app/"]
    if not any(path.startswith(p) for p in allowed_prefixes):
        return f"ERROR: chemin non autorisé. Préfixes valides : {allowed_prefixes}"
    try:
        return Path(path).read_text(encoding="utf-8")
    except Exception as exc:
        return f"ERROR: {exc}"


def _tool_write_file(path: str, content: str, workspace_path: str) -> str:
    rel = _resolve_relpath(path, workspace_path)
    if rel is None:
        return (
            f"ERROR: {path} n'est pas dans la liste blanche.\n"
            f"Fichiers autorisés :\n"
            + "\n".join(f"  {workspace_path}/{p}" for p in sorted(_ALLOWED_WRITE_RELPATHS))
        )
    abs_path = Path(workspace_path) / rel
    try:
        abs_path.write_text(content, encoding="utf-8")
        log.info("ml_agent.write_file", path=str(abs_path), chars=len(content))
        return f"OK: {abs_path} écrit ({len(content)} caractères)"
    except Exception as exc:
        return f"ERROR: {exc}"


def _tool_run_retrain(sport: str, workspace_path: str) -> dict:
    if sport not in ("ligue1", "nba"):
        return {"error": f"Sport invalide : {sport}. Valeurs acceptées : ligue1, nba"}

    env = {**os.environ, "PYTHONPATH": f"{workspace_path}/predictor"}
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, '{workspace_path}/predictor')\n"
        "from src.jobs.retrain import run_retrain\n"
        "from src.config import load_settings\n"
        "cfg = load_settings()\n"
        f"result = run_retrain('{sport}', cfg.model_storage_path)\n"
        "print(json.dumps(result))\n"
    )
    log.info("ml_agent.run_retrain.start", sport=sport)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        if proc.returncode != 0:
            stderr = proc.stderr[-3000:] if proc.stderr else "(no stderr)"
            log.warning("ml_agent.run_retrain.failed", sport=sport, stderr=stderr[:200])
            return {"error": stderr}
        lines = [l for l in proc.stdout.strip().splitlines() if l.startswith("{")]
        if not lines:
            return {"error": f"Aucune sortie JSON. stdout: {proc.stdout[-500:]}"}
        result = json.loads(lines[-1])
        log.info("ml_agent.run_retrain.done", sport=sport, promoted=result.get("promoted"))
        return result
    except subprocess.TimeoutExpired:
        return {"error": "Timeout retrain (>15 min)"}
    except json.JSONDecodeError as exc:
        return {"error": f"JSON invalide : {exc}"}
    except Exception as exc:
        return {"error": str(exc)}


def _tool_git_status(workspace_path: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", workspace_path, "status", "--short"],
            capture_output=True, text=True, timeout=10,
        )
        return proc.stdout.strip() or "(aucune modification)"
    except Exception as exc:
        return f"ERROR: {exc}"


def _tool_git_restore_file(path: str, workspace_path: str) -> str:
    rel = _resolve_relpath(path, workspace_path)
    if rel is None:
        return f"ERROR: {path} n'est pas dans la liste blanche"
    try:
        proc = subprocess.run(
            ["git", "-C", workspace_path, "restore", rel],
            capture_output=True, text=True, timeout=10,
        )
        if proc.returncode != 0:
            return f"ERROR: {proc.stderr}"
        log.info("ml_agent.git_restore", path=rel)
        return f"OK: {rel} restauré"
    except Exception as exc:
        return f"ERROR: {exc}"


def _tool_git_commit_and_push(
    files: list[str],
    message: str,
    workspace_path: str,
    github_token: str,
) -> str:
    # Validation de la whitelist
    rels: list[str] = []
    for f in files:
        rel = _resolve_relpath(f, workspace_path)
        if rel is None:
            return f"ERROR: {f} hors liste blanche — commit annulé"
        rels.append(rel)

    # Validation format Conventional Commits
    _CC_PREFIXES = ("feat(", "fix(", "perf(", "refactor(")
    if not any(message.startswith(p) for p in _CC_PREFIXES):
        return (
            "ERROR: message ne respecte pas Conventional Commits. "
            "Commence par feat(, fix(, perf( ou refactor("
        )

    ws = workspace_path
    try:
        subprocess.run(["git", "-C", ws, "config", "user.email", "ml-agent@sports-predictor.local"], check=True, capture_output=True)
        subprocess.run(["git", "-C", ws, "config", "user.name",  "ML Improvement Agent"],            check=True, capture_output=True)

        for rel in rels:
            subprocess.run(["git", "-C", ws, "add", rel], check=True, capture_output=True)

        full_msg = f"{message}\n\nCo-Authored-By: ML Improvement Agent <ml-agent@sports-predictor.local>"
        subprocess.run(["git", "-C", ws, "commit", "-m", full_msg], check=True, capture_output=True)
        log.info("ml_agent.git_committed", files=rels, message=message)

        if github_token:
            proc = subprocess.run(
                ["git", "-C", ws, "remote", "get-url", "origin"],
                capture_output=True, text=True,
            )
            remote_url = proc.stdout.strip()
            if remote_url.startswith("https://"):
                auth_url = remote_url.replace("https://", f"https://{github_token}@", 1)
            elif remote_url.startswith("git@github.com:"):
                repo_path = remote_url.removeprefix("git@github.com:")
                auth_url = f"https://{github_token}@github.com/{repo_path}"
            else:
                auth_url = remote_url

            subprocess.run(["git", "-C", ws, "push", auth_url, "master"], check=True, capture_output=True)
            log.info("ml_agent.git_pushed", sport="master")
            return "OK: commit créé et pushé sur master"
        else:
            log.warning("ml_agent.git_no_token", note="GITHUB_TOKEN absent — push ignoré")
            return "OK: commit créé (GITHUB_TOKEN absent — push ignoré)"

    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else str(exc.stderr)
        return f"ERROR: commande git échouée : {stderr[:500]}"
    except Exception as exc:
        return f"ERROR: {exc}"


# ── Tool dispatcher ────────────────────────────────────────────────────────────

def _serialize(obj: Any) -> Any:
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return float(obj)
    return str(obj)


def _execute_tool(
    name: str,
    inputs: dict,
    workspace_path: str,
    github_token: str,
) -> Any:
    try:
        if name == "read_file":
            return _tool_read_file(inputs["path"], workspace_path)
        if name == "write_file":
            return _tool_write_file(inputs["path"], inputs["content"], workspace_path)
        if name == "run_retrain":
            return _tool_run_retrain(inputs["sport"], workspace_path)
        if name == "git_status":
            return _tool_git_status(workspace_path)
        if name == "git_restore_file":
            return _tool_git_restore_file(inputs["path"], workspace_path)
        if name == "git_commit_and_push":
            return _tool_git_commit_and_push(
                inputs["files"], inputs["message"], workspace_path, github_token,
            )
        return {"error": f"outil inconnu : {name}"}
    except Exception as exc:
        log.warning("ml_agent.tool_error", tool=name, error=str(exc))
        return {"error": str(exc)}


# ── Main agent loop ────────────────────────────────────────────────────────────

def run_ml_improvement(
    sport: str,
    model_storage_path: str,
    anthropic_api_key: str,
    github_token: str,
    workspace_path: str = "/workspace",
) -> dict:
    """Lance l'agent d'amélioration ML. Retourne un dict de métriques."""
    if not anthropic_api_key:
        log.warning("ml_improvement.skipped", reason="ANTHROPIC_API_KEY manquant")
        return {"status": "skipped", "reason": "no_api_key"}

    try:
        import anthropic
    except ImportError:
        log.error("ml_improvement.import_error", reason="package anthropic non installé")
        return {"status": "error", "reason": "import_error"}

    ctx = _fetch_context(sport)
    system_prompt = _build_system_prompt(sport, ctx, workspace_path)
    client = anthropic.Anthropic(api_key=anthropic_api_key)

    messages: list[dict] = [
        {
            "role": "user",
            "content": (
                f"Lance une session d'amélioration pour le modèle {sport.upper()}. "
                "Analyse les métriques fournies dans le system prompt, identifie "
                "l'amélioration la plus prometteuse, applique-la et teste-la."
            ),
        }
    ]

    promoted_this_session = False
    commit_message_used: str | None = None

    try:
        for turn in range(_MAX_TURNS):
            response = create_message(
                client,
                model=_MODEL,
                max_tokens=_MAX_TOKENS,
                system=system_prompt,
                tools=_TOOLS,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                log.info("ml_improvement.done", sport=sport, turns=turn + 1, promoted=promoted_this_session)
                break

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue

                    log.info(
                        "ml_agent.tool_call",
                        tool=block.name,
                        inputs=str(block.input)[:160],
                    )
                    result = _execute_tool(block.name, block.input, workspace_path, github_token)

                    # Tracking: a-t-on promu un modèle ?
                    if block.name == "run_retrain" and isinstance(result, dict):
                        if result.get("promoted"):
                            promoted_this_session = True
                    if block.name == "git_commit_and_push" and isinstance(result, str) and result.startswith("OK"):
                        commit_message_used = block.input.get("message")

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result, default=_serialize),
                    })
                messages.append({"role": "user", "content": tool_results})
                continue

            break

    except Exception as exc:
        log.error("ml_improvement.error", sport=sport, error=str(exc))
        return {"status": "error", "sport": sport, "error": str(exc)}

    return {
        "status": "success",
        "sport": sport,
        "promoted": promoted_this_session,
        "commit_message": commit_message_used,
        "turns": len([m for m in messages if m["role"] == "assistant"]),
    }
