"""`uv run cognivex <command>`: database and demo-data utilities."""

import argparse

from cognivex_api.core.config import get_settings
from cognivex_api.core.db import Base, make_engine, make_session_factory


def main() -> None:
    parser = argparse.ArgumentParser(prog="cognivex")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db", help="create tables directly (dev only; prefer alembic upgrade)")
    sub.add_parser("seed", help="load deterministic demo tenants and print their API keys")
    sub.add_parser("stream-demo", help="simulate an order stream and print detected anomalies")
    demo = sub.add_parser("demo", help="capstone: run the Helio journey through every module")
    demo.add_argument("--full", action="store_true", help="full training budgets (slower)")
    demo.add_argument("--report", help="also write the Markdown report to this file")
    args = parser.parse_args()

    from cognivex_api import models  # noqa: F401

    if args.cmd == "demo":  # isolated temp database and model folder; touches nothing else
        from cognivex_api import demo as capstone

        raise SystemExit(capstone.main(quick=not args.full, out=args.report))

    if args.cmd == "stream-demo":
        from cognivex_api.modules.ingestion.stream import detect, simulate_stream

        for alert in detect(simulate_stream()):
            print(alert)
        return

    engine = make_engine(get_settings().database_url)
    if args.cmd == "init-db":
        Base.metadata.create_all(engine)
        print("tables created")
    elif args.cmd == "seed":
        from cognivex_api.modules.warehouse.seed import seed_demo

        with make_session_factory(engine)() as session:
            tenants = seed_demo(session)
            session.commit()
        for t in tenants:
            print(f"{t.slug}: " + ", ".join(f"{role}={key}" for role, key in t.keys.items()))
        print("Store these keys now; only their hashes are saved.")


if __name__ == "__main__":
    main()
