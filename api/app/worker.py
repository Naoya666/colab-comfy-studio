"""Persistent queue and independent watchdog processes. No browser dependency."""

import argparse
import logging
import signal
import time

from .config import settings
from .db import Store
from .gpu.node_persistence import env_flag

log = logging.getLogger("studio.worker")
running = True


def stop(*_):
    global running
    running = False


def _run_ccu_tick(store: Store) -> None:
    try:
        from .gpu.ccu import tick_ccu
        from .gpu.cu_guard import CuGuardService
        from .gpu.repository import Repository

        repo = Repository(store)
        owner_ids = sorted(
            {str(account["owner_id"]) for account in repo.list("accounts") if account.get("owner_id")}
        )
    except Exception as exc:  # noqa: BLE001 - never stop the queue for accounting
        log.warning("ccu tick owner scan failed: %s", type(exc).__name__)
        return
    for owner_id in owner_ids:
        try:
            tick_ccu(repo, owner_id)
            CuGuardService(repo).enforce(owner_id)
        except Exception as exc:  # noqa: BLE001 - isolate owner failures
            log.warning("ccu tick failed for owner=%s: %s", owner_id, type(exc).__name__)


def _run_telegram_dispatch(store: Store) -> None:
    try:
        from .telegram_notify import dispatch_pending

        dispatch_pending(store)
    except Exception as exc:  # noqa: BLE001 - never stop the queue for notifications
        log.warning("telegram dispatch failed: %s", type(exc).__name__)


def _run_telegram_periodic(store: Store) -> None:
    try:
        from .telegram_notify import periodic_tick

        periodic_tick(store)
    except Exception as exc:  # noqa: BLE001 - never stop the queue for notifications
        log.warning("telegram periodic tick failed: %s", type(exc).__name__)


def _run_dataset_zip_import(store: Store) -> bool:
    try:
        from .gpu.dataset_service import process_next_zip_import

        result = process_next_zip_import(store, stopping=lambda: not running)
        if result is not None:
            log.info(
                "dataset_zip_import=%s state=%s imported=%s",
                result.get("id"),
                result.get("state"),
                result.get("imported_count"),
            )
            return True
    except Exception as exc:  # noqa: BLE001 - isolate dataset import failures from GPU worker
        log.warning("dataset zip import tick failed: %s", type(exc).__name__)
    return False


def _run_drive_encryption_migration(store: Store) -> bool:
    try:
        from .gpu.drive_encryption_jobs_db import pick_next_queued_migration_job_id

        job_id = pick_next_queued_migration_job_id(store)
        if job_id is None:
            return False
        from .gpu.drive_encryption_migration import run_migration_job
        from .gpu.repository import Repository

        result = run_migration_job(Repository(store), job_id, stopping=lambda: not running)
        if result is not None:
            prog = result.get("progress") or {}
            log.info(
                "drive_encryption_migration=%s state=%s completed=%s/%s",
                result.get("id"),
                result.get("state"),
                prog.get("completed_items"),
                prog.get("total_items"),
            )
            return True
    except Exception as exc:  # noqa: BLE001 - isolate encryption migration failures from GPU worker
        log.warning("drive encryption migration tick failed: %s", type(exc).__name__)
    return False


def _run_drive_account_migration(store: Store) -> bool:
    try:
        from .gpu.drive_account_migration_jobs_db import pick_next_queued_account_migration_job_id

        job_id = pick_next_queued_account_migration_job_id(store)
        if job_id is None:
            return False
        from .gpu.drive_account_migration import get_migration_capabilities, run_account_migration_job
        from .gpu.repository import Repository

        if not get_migration_capabilities().get("copy_enabled"):
            return False
        result = run_account_migration_job(Repository(store), job_id, stopping=lambda: not running)
        if result is not None:
            prog = result.get("progress") or {}
            log.info(
                "drive_account_migration=%s state=%s completed=%s/%s",
                result.get("id"),
                result.get("state"),
                prog.get("completed_items"),
                prog.get("total_items"),
            )
            return True
    except Exception as exc:  # noqa: BLE001 - isolate account migration failures from GPU worker
        log.warning("drive account migration tick failed: %s", type(exc).__name__)
    return False


def _run_drive_migrations_step(store: Store) -> bool:
    return _run_drive_encryption_migration(store) or _run_drive_account_migration(store)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["worker", "watchdog", "model-worker"], default="worker", nargs="?")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    # Colab proxy credentials appear in HTTP query strings; never log URLs.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    store = Store(settings.database_url)
    from .gpu.repository import Repository

    repo = Repository(store)
    scheduler = None
    transfer_tick_fn = None
    restart_pool = None
    ccu_pool = None
    tg_pool = None
    zip_import_pool = None
    drive_migration_pool = None
    if args.mode == "model-worker":
        from .gpu.model_library import transfer_tick as transfer_tick_fn
    elif args.mode == "watchdog":
        from .gpu.scheduler_watchdog import WatchdogScheduler

        scheduler = WatchdogScheduler(repo)
    else:
        from .gpu.scheduler import Scheduler

        scheduler = Scheduler(repo)
        if args.mode == "worker" and not args.once:
            from concurrent.futures import ThreadPoolExecutor

            restart_pool = ThreadPoolExecutor(max_workers=1)
            ccu_pool = ThreadPoolExecutor(max_workers=1)
            tg_pool = ThreadPoolExecutor(max_workers=1)
            zip_import_pool = ThreadPoolExecutor(max_workers=1)
            drive_migration_pool = ThreadPoolExecutor(max_workers=1)
    last_ccu_tick = 0.0
    last_tg_dispatch = 0.0
    last_tg_periodic = 0.0
    restart_future = None
    ccu_future = None
    tg_future = None
    zip_import_future = None
    drive_migration_future = None
    while running:
        advanced = False
        fast_control = env_flag("NATIVE_FAST_CONTROL_PLANE", True)
        try:
            if args.mode == "model-worker":
                assert transfer_tick_fn is not None
                result = transfer_tick_fn(repo, stopping=lambda: not running)
            else:
                assert scheduler is not None
                result = scheduler.watchdog() if args.mode == "watchdog" else scheduler.tick()
            if args.mode == "worker" and (restart_future is None or restart_future.done()):
                from .gpu.native_restart import tick as restart_tick

                if restart_future is not None:
                    completed, restart_future = restart_future, None
                    try:
                        completed.result()
                    except Exception as exc:  # noqa: BLE001 - isolate restart worker failures
                        log.warning("native restart tick failed: %s", type(exc).__name__)
                if restart_pool:
                    restart_future = restart_pool.submit(restart_tick, repo)
                else:
                    try:
                        restart_tick(repo)
                    except Exception as exc:  # noqa: BLE001
                        log.warning("native restart tick failed: %s", type(exc).__name__)
            if args.mode == "worker" and time.time() - last_ccu_tick >= 60:
                if ccu_future is not None and ccu_future.done():
                    completed_ccu, ccu_future = ccu_future, None
                    try:
                        completed_ccu.result()
                    except Exception as exc:  # noqa: BLE001 - never let ccu_future wedge
                        log.warning("ccu background tick failed: %s", type(exc).__name__)
                if ccu_future is None:
                    last_ccu_tick = time.time()
                    if fast_control and ccu_pool is not None:
                        ccu_future = ccu_pool.submit(_run_ccu_tick, store)
                    else:
                        _run_ccu_tick(store)
            if args.mode == "worker":
                now_ts = time.time()
                if tg_future is not None and tg_future.done():
                    completed_tg, tg_future = tg_future, None
                    try:
                        completed_tg.result()
                    except Exception as exc:  # noqa: BLE001
                        log.warning("telegram background tick failed: %s", type(exc).__name__)
                if tg_future is None and (now_ts - last_tg_dispatch >= 2.0 or now_ts - last_tg_periodic >= 60.0):
                    run_periodic = now_ts - last_tg_periodic >= 60.0
                    last_tg_dispatch = now_ts
                    if run_periodic:
                        last_tg_periodic = now_ts

                    def _tg_step(do_periodic=run_periodic):
                        if do_periodic:
                            _run_telegram_periodic(store)
                        _run_telegram_dispatch(store)

                    if tg_pool is not None:
                        tg_future = tg_pool.submit(_tg_step)
                    else:
                        _tg_step()
                if zip_import_future is not None and zip_import_future.done():
                    completed_zip, zip_import_future = zip_import_future, None
                    try:
                        completed_zip.result()
                    except Exception as exc:  # noqa: BLE001
                        log.warning("dataset zip import background tick failed: %s", type(exc).__name__)
                if zip_import_future is None:
                    if zip_import_pool is not None:
                        zip_import_future = zip_import_pool.submit(_run_dataset_zip_import, store)
                    else:
                        _run_dataset_zip_import(store)
                if drive_migration_future is not None and drive_migration_future.done():
                    completed_mig, drive_migration_future = drive_migration_future, None
                    try:
                        completed_mig.result()
                    except Exception as exc:  # noqa: BLE001
                        log.warning(
                            "drive encryption migration background tick failed: %s",
                            type(exc).__name__,
                        )
                if drive_migration_future is None:
                    if drive_migration_pool is not None:
                        drive_migration_future = drive_migration_pool.submit(
                            _run_drive_migrations_step, store
                        )
                    else:
                        _run_drive_migrations_step(store)
            advanced = bool(result.get("advanced"))
            if advanced:
                log.info("job=%s state=%s", result.get("job_id"), result.get("state"))
        except Exception as exc:
            # Exception bodies and provider HTTP responses can contain credentials.
            log.error("worker tick failed: %s", type(exc).__name__)
        if args.once:
            break
        if not (fast_control and advanced):
            time.sleep(max(0.1, args.interval))
    if restart_pool:
        restart_pool.shutdown()
    if ccu_pool:
        ccu_pool.shutdown()
    if tg_pool:
        tg_pool.shutdown()
    if zip_import_pool:
        zip_import_pool.shutdown()
    if drive_migration_pool:
        drive_migration_pool.shutdown()


if __name__ == "__main__":
    main()
