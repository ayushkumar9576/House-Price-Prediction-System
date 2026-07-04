"""
fix_mlflow.py
-------------
Manage MLflow SQLite database cleanup.

Usage:
    python fix_mlflow.py --list                          # List all experiments and models
    python fix_mlflow.py --deleted                       # Hard delete soft-deleted experiments
    python fix_mlflow.py --experiment                    # Hard delete all ACTIVE experiments
    python fix_mlflow.py --model                         # Hard delete all registered models
    python fix_mlflow.py --deleted --model --experiment  # Combine flags
"""

import argparse
import sqlite3


def _resolve_db_path(override: str | None) -> str:
    """Return the MLflow SQLite DB path.

    Resolution order:
      1. --db-path CLI argument (if provided)
      2. ZenML active stack's MLflow tracking URI (automatic)
    """
    if override:
        return override
    try:
        from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
        uri = get_tracking_uri()          # e.g. "sqlite:////path/to/mlflow.db"
        if uri.startswith("sqlite:///"):
            return uri[len("sqlite:///"):]
        raise ValueError(f"Tracking URI is not SQLite: {uri}")
    except Exception as exc:
        raise SystemExit(
            f"Could not resolve MLflow DB path automatically: {exc}\n"
            "Pass it manually with:  python fix_mlflow.py --db-path /path/to/mlflow.db"
        )


def get_tables(cursor):
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    return [t[0] for t in cursor.fetchall()]


def show_status(cursor, tables):
    print("\n── Current Status ──────────────────────────────")
    cursor.execute("SELECT experiment_id, name, lifecycle_stage FROM experiments")
    for r in cursor.fetchall():
        print(f"  Experiment: ID={r[0]} | Name={r[1]} | Stage={r[2]}")
    if "registered_models" in tables:
        cursor.execute("SELECT name FROM registered_models")
        models = cursor.fetchall()
        if models:
            for m in models:
                print(f"  Model: {m[0]}")
        else:
            print("  No registered models.")
    print("────────────────────────────────────────────────\n")


def delete_experiment_rows(cursor, exp_id, name):
    print(f"  Deleting: '{name}' (ID={exp_id})")
    cursor.execute("DELETE FROM metrics WHERE run_uuid IN (SELECT run_uuid FROM runs WHERE experiment_id = ?)", (exp_id,))
    cursor.execute("DELETE FROM params WHERE run_uuid IN (SELECT run_uuid FROM runs WHERE experiment_id = ?)", (exp_id,))
    cursor.execute("DELETE FROM tags WHERE run_uuid IN (SELECT run_uuid FROM runs WHERE experiment_id = ?)", (exp_id,))
    cursor.execute("DELETE FROM latest_metrics WHERE run_uuid IN (SELECT run_uuid FROM runs WHERE experiment_id = ?)", (exp_id,))
    cursor.execute("DELETE FROM runs WHERE experiment_id = ?", (exp_id,))
    cursor.execute("DELETE FROM experiment_tags WHERE experiment_id = ?", (exp_id,))
    cursor.execute("DELETE FROM experiments WHERE experiment_id = ?", (exp_id,))


def handle_deleted(cursor):
    """Hard delete all soft-deleted experiments."""
    print("\n[--deleted] Hard deleting soft-deleted experiments...")
    cursor.execute("SELECT experiment_id, name FROM experiments WHERE lifecycle_stage = 'deleted'")
    rows = cursor.fetchall()
    if not rows:
        print("  Nothing to delete — no soft-deleted experiments found.")
        return
    for exp_id, name in rows:
        delete_experiment_rows(cursor, exp_id, name)
    print(f"  Done! {len(rows)} soft-deleted experiment(s) permanently removed.")


def handle_experiment(cursor):
    """Hard delete all ACTIVE experiments (excluding Default)."""
    print("\n[--experiment] Hard deleting all active experiments...")
    cursor.execute("SELECT experiment_id, name FROM experiments WHERE lifecycle_stage = 'active' AND name != 'Default'")
    rows = cursor.fetchall()
    if not rows:
        print("  Nothing to delete — no active experiments found (excluding Default).")
        return
    for exp_id, name in rows:
        delete_experiment_rows(cursor, exp_id, name)
    print(f"  Done! {len(rows)} active experiment(s) permanently removed.")


def handle_model(cursor, tables):
    """Hard delete all registered models."""
    print("\n[--model] Hard deleting all registered models...")
    if "registered_models" not in tables:
        print("  No registered_models table found in DB.")
        return
    cursor.execute("SELECT name FROM registered_models")
    models = cursor.fetchall()
    if not models:
        print("  Nothing to delete — no registered models found.")
        return
    for (model_name,) in models:
        print(f"  Deleting model: '{model_name}'")
        cursor.execute("DELETE FROM model_version_tags WHERE name = ?", (model_name,))
        cursor.execute("DELETE FROM model_versions WHERE name = ?", (model_name,))
        cursor.execute("DELETE FROM registered_model_tags WHERE name = ?", (model_name,))
        cursor.execute("DELETE FROM registered_models WHERE name = ?", (model_name,))
    print(f"  Done! {len(models)} registered model(s) permanently removed.")


def handle_list(cursor, tables):
    """List all active experiments, deleted experiments, and registered models."""
    SEP = "─" * 55

    # Active experiments
    print(f"\n{SEP}")
    print("  ACTIVE EXPERIMENTS")
    print(SEP)
    cursor.execute("SELECT experiment_id, name FROM experiments WHERE lifecycle_stage = 'active'")
    rows = cursor.fetchall()
    if not rows:
        print("  (none)")
    else:
        for r in rows:
            cursor.execute("SELECT COUNT(*) FROM runs WHERE experiment_id = ? AND lifecycle_stage = 'active'", (r[0],))
            run_count = cursor.fetchone()[0]
            print(f"  ID={r[0]:<4} | {r[1]:<35} | {run_count} run(s)")

    # Deleted experiments
    print(f"\n{SEP}")
    print("  SOFT-DELETED EXPERIMENTS")
    print(SEP)
    cursor.execute("SELECT experiment_id, name FROM experiments WHERE lifecycle_stage = 'deleted'")
    rows = cursor.fetchall()
    if not rows:
        print("  (none)")
    else:
        for r in rows:
            cursor.execute("SELECT COUNT(*) FROM runs WHERE experiment_id = ?", (r[0],))
            run_count = cursor.fetchone()[0]
            print(f"  ID={r[0]:<4} | {r[1]:<35} | {run_count} run(s)")

    # Registered models
    print(f"\n{SEP}")
    print("  REGISTERED MODELS")
    print(SEP)
    if "registered_models" not in tables:
        print("  (no registered_models table found)")
    else:
        cursor.execute("SELECT name, creation_time FROM registered_models")
        models = cursor.fetchall()
        if not models:
            print("  (none)")
        else:
            for model_name, created in models:
                cursor.execute("SELECT version, current_stage FROM model_versions WHERE name = ?", (model_name,))
                versions = cursor.fetchall()
                version_info = ", ".join([f"v{v[0]}({v[1]})" for v in versions]) if versions else "no versions"
                print(f"  {model_name:<35} | {version_info}")
    print(f"{SEP}\n")


def main():
    parser = argparse.ArgumentParser(
        description="MLflow SQLite cleanup tool.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("--list",       action="store_true", help="List all experiments (active & deleted) and registered models")
    parser.add_argument("--deleted",    action="store_true", help="Hard delete soft-deleted experiments")
    parser.add_argument("--experiment", action="store_true", help="Hard delete all active experiments")
    parser.add_argument("--model",      action="store_true", help="Hard delete all registered models")
    parser.add_argument("--db-path",    default=None,        help="Path to mlflow.db (auto-detected from ZenML if omitted)")
    args = parser.parse_args()

    if not any([args.list, args.deleted, args.experiment, args.model]):
        parser.print_help()
        print("\nNo flag provided. Use --list, --deleted, --experiment, or --model.")
        return

    db_path = _resolve_db_path(args.db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    tables = get_tables(cursor)

    if args.list:
        handle_list(cursor, tables)
        conn.close()
        return

    print("── Before ──────────────────────────────────────")
    show_status(cursor, tables)

    if args.deleted:
        handle_deleted(cursor)

    if args.experiment:
        handle_experiment(cursor)

    if args.model:
        handle_model(cursor, tables)

    conn.commit()

    print("\n── After ───────────────────────────────────────")
    show_status(cursor, tables)

    conn.close()
    print("All done!")


if __name__ == "__main__":
    main()
