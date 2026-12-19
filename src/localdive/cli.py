import importlib.util
import json
import math
import os
import platform
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Annotated, Any, TextIO

import typer

from localdive import __version__, api
from localdive.agent.result import ConfirmationUnavailable
from localdive.config import (
    available_profiles,
    config_path,
    configured_secrets,
    load_config,
    profile_config,
    redact_secrets,
    redact_text,
    resolve_decider,
    save_config,
)
from localdive.doctor import Check, prove, prove_models
from localdive.install import (
    NoRuntime,
    keep_settings,
    models_of,
    plan,
    recommend_profile,
    too_large,
)
from localdive.interfaces import Point
from localdive.linux_session import NO_DESKTOP
from localdive.overlay.compositor import x11_compositor_running
from localdive.providers import OllamaClient, ProviderError
from localdive.providers.detect import detect_runtimes
from localdive.report import (
    describe_error,
    failure,
    log_path,
    logged_run,
    print_events,
    use_safe_output,
)
from localdive.session.autostart import AutostartManager
from localdive.session.instance import InstanceControl, notify_instance

app = typer.Typer(
    help="The fully local, free and open source alternative to OpenAI Skydive.",
    no_args_is_help=False,
)
models_app = typer.Typer(help="List and install local models.")
config_app = typer.Typer(help="Inspect and edit the configuration.")
autostart_app = typer.Typer(help="Start localdive automatically after login.")
app.add_typer(models_app, name="models")
app.add_typer(config_app, name="config")
app.add_typer(autostart_app, name="autostart")
benchmark_app = typer.Typer(help="Measure localdive latency.")
app.add_typer(benchmark_app, name="benchmark")
_INSTALL_URL = "https://github.com/EschatiaLabs/localdive#install"


def _instance_control() -> InstanceControl:
    return InstanceControl()


def _autostart_manager() -> AutostartManager:
    return AutostartManager()


def run_headless(
    session: Any,
    *,
    stream: TextIO | None = None,
    until: Callable[[Any], bool] | None = None,
    stop_requested: threading.Event | None = None,
) -> None:
    """Print the duplex event stream as one JSON object per line."""
    output = stream or sys.stdout
    subscriber = session.bus.subscribe()
    try:
        session.start()
        while stop_requested is None or not stop_requested.is_set():
            try:
                event = subscriber.get(timeout=0.2)
            except queue.Empty:
                continue
            output.write(
                json.dumps(
                    {"type": event.type, "data": event.data, "ts": event.ts},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            output.flush()
            if until is not None and until(event):
                return
    except KeyboardInterrupt:
        return
    finally:
        session.stop()


def up(
    *,
    headless: bool = False,
    listen: str | None = None,
    voice: bool | None = None,
) -> None:
    if listen is not None and listen not in {"always", "push_to_talk", "off"}:
        raise typer.BadParameter(
            "listen mode must be always, push_to_talk, or off",
            param_hint="--listen",
        )
    from localdive.events import bus as application_bus

    stop_requested = threading.Event()
    control = _instance_control()

    def show_existing() -> None:
        application_bus.emit("instance.show")

    def stop_existing() -> None:
        stop_requested.set()
        application_bus.emit("instance.stop")

    try:
        owned = control.start(
            on_show=show_existing,
            on_stop=stop_existing,
        )
    except OSError as error:
        typer.echo(describe_error(error), err=True)
        raise typer.Exit(1) from None
    if not owned:
        typer.echo("localdive is already running; brought its bar forward.")
        return

    try:
        # An old login entry must not keep localdive from starting.
        with suppress(OSError):
            _autostart_manager().refresh()
        config = load_config()
        if listen is not None:
            config["listen"]["mode"] = listen
        if voice is not None:
            config["reply"]["voice"] = voice
            if not voice and listen is None:
                config["listen"]["mode"] = "off"
        api.configure(config)

        if headless:
            from localdive.session.duplex import create_local_session

            session = create_local_session(
                config,
                listen_mode=str(config["listen"]["mode"]),
                reply_voice=voice,
                can_ask=False,
            )
            run_headless(session, stop_requested=stop_requested)
            return

        if not _display_available():
            typer.echo(
                "The overlay needs a desktop display. On Linux, use an X11 session or set DISPLAY."
            )
            raise typer.Exit(1)
        try:
            _qt_application()
            from localdive.overlay.app import run_up
        except Exception as error:
            _warn_qt(error)
            raise typer.Exit(1) from None

        run_up(config)
    except typer.Exit:
        raise
    except Exception as error:
        typer.echo(describe_error(error), err=True)
        raise typer.Exit(1) from None
    finally:
        control.close()


@app.callback(invoke_without_command=True)
def root(
    ctx: typer.Context,
    show_version: bool = typer.Option(
        False,
        "--version",
        help="Print the localdive version and exit.",
        is_eager=True,
    ),
) -> None:
    if show_version:
        version()
        raise typer.Exit
    if ctx.invoked_subcommand is None:
        up()


@benchmark_app.command("duplex")
def benchmark_duplex(
    real: bool = typer.Option(False, "--real", help="Use configured models and microphone."),
    warmup: int = typer.Option(1, "--warmup", min=0, help="Warm-up cycles."),
    runs: int = typer.Option(3, "--runs", min=1, help="Measured cycles."),
    timeout: float = typer.Option(60.0, "--timeout", min=0.1, help="Seconds per phase."),
    output: Annotated[Path, typer.Option("--output", "-o", help="Destination JSON report.")] = (
        Path("duplex-benchmark.json")
    ),
) -> None:
    """Benchmark a duplex session with fake components or guided live input."""
    from localdive.benchmark.duplex import METRICS, fake_run

    if real:
        from localdive.benchmark.live import live_run

        try:
            data = live_run(warmup, runs, timeout, typer.echo)
        except (RuntimeError, ImportError, OSError) as exc:
            typer.echo(f"Could not run the live benchmark: {exc}", err=True)
            from localdive.benchmark.duplex import report

            data = report("real", [], [])
            data["startup_error"] = "session_start_failed"
    else:
        data = fake_run(warmup, runs)
    try:
        output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        typer.echo(f"Could not write the report: {exc}", err=True)
        raise typer.Exit(1) from None
    for group in ("warmup", "measured"):
        typer.echo(f"\n{group}")
        typer.echo(
            f"{'Metric':32} {'Count':>5} {'Median ms':>10} {'p90 ms':>10} "
            f"{'Failed':>6} {'Timeout':>7}"
        )
        for name in METRICS:
            row = data[group]["summary"][name]
            median = f"{row['median_ms']:.2f}" if row["median_ms"] is not None else "-"
            p90 = f"{row['p90_ms']:.2f}" if row["p90_ms"] is not None else "-"
            typer.echo(
                f"{name:32} {row['count']:5} {median:>10} {p90:>10} "
                f"{row['failed']:6} {row['timeouts']:7}"
            )
        for phase, counts in data[group]["phase_status"].items():
            typer.echo(
                f"{phase} attempts  completed={counts['completed']} "
                f"failed={counts['failed']} timeout={counts['timeout']}"
            )
    typer.echo(f"Report written to {output}")
    if (
        data.get("startup_error")
        or any(attempt["status"] != "completed" for attempt in data["measured"]["attempts"])
        or any(r["failed"] or r["timeouts"] for r in data["measured"]["summary"].values())
    ):
        raise typer.Exit(1)


@app.command("up")
def up_command(
    headless: bool = typer.Option(
        False, "--headless", help="No overlay. Print every event as one JSON line."
    ),
    listen: str | None = typer.Option(
        None, "--listen", help="Microphone: always, push_to_talk or off."
    ),
    voice: bool | None = typer.Option(
        None, "--voice/--no-voice", help="Speak the replies aloud, or only show them."
    ),
) -> None:
    """Start the overlay, voice input, and hotkeys."""
    up(headless=headless, listen=listen, voice=voice)


@app.command("stop")
def stop_command() -> None:
    """Stop the running localdive instance."""
    if not notify_instance("stop"):
        typer.echo("No running localdive instance was found.")
        raise typer.Exit(1)
    typer.echo("localdive is stopping.")


@autostart_app.command("enable")
def autostart_enable() -> None:
    """Start localdive after the current user logs in."""
    try:
        path = _autostart_manager().enable()
    except (OSError, RuntimeError) as error:
        typer.echo(describe_error(error), err=True)
        raise typer.Exit(1) from None
    location = f" at {path}" if path is not None else ""
    typer.echo(f"Autostart enabled{location}.")


@autostart_app.command("disable")
def autostart_disable() -> None:
    """Do not start localdive automatically after login."""
    try:
        _autostart_manager().disable()
    except (OSError, RuntimeError) as error:
        typer.echo(describe_error(error), err=True)
        raise typer.Exit(1) from None
    typer.echo("Autostart disabled.")


@autostart_app.command("status")
def autostart_status() -> None:
    """Report whether login startup is enabled."""
    try:
        enabled = _autostart_manager().status()
    except (OSError, RuntimeError) as error:
        typer.echo(describe_error(error), err=True)
        raise typer.Exit(1) from None
    typer.echo("enabled" if enabled else "disabled")


# Scripts rely on these numbers. docs/cli.md lists them.
EXIT_CODES = {
    "not_found": 3,
    "unverified": 4,
    "needs_user": 5,
    "declined": 6,
    "model_error": 7,
    "limit": 8,
    "stopped": 130,
}


def _exit_with_error(result: dict[str, Any]) -> None:
    if result.get("ok"):
        return
    for line in failure(result):
        typer.echo(line, err=True)
    raise typer.Exit(EXIT_CODES.get(str(result.get("code")), 1))


@contextmanager
def _stop_on_interrupt() -> Iterator[None]:
    try:
        yield
    except KeyboardInterrupt:
        typer.echo("Stopped with Ctrl+C.", err=True)
        raise typer.Exit(EXIT_CODES["stopped"]) from None


TEMPORARY_POINTER_SECONDS = 3.0
HEADLESS_POINTER_HINT = "Run `localdive up` to see the pointer on screen."


def _display_available() -> bool:
    if sys.platform != "linux":
        return True
    return any(os.environ.get(name) for name in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM"))


def _qt_application() -> Any:
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _qt_fix(detail: str) -> str:
    if "No module named" in detail and "PySide6" in detail:
        return f"Install localdive[ui] from source: {_INSTALL_URL}"
    if "libEGL.so" in detail:
        return "Install libegl1 (Debian/Ubuntu: apt install libegl1)."
    return (
        "Install the Qt system libraries for your OS and check the Qt platform plugin "
        "and display settings."
    )


def _warn_qt(error: Exception) -> None:
    detail = describe_error(error)
    typer.echo(f"Warning: Qt is unavailable: {detail} Fix: {_qt_fix(detail)}")


class _TemporaryOverlay:
    def __init__(self, application: Any, pointer: Any) -> None:
        self._application = application
        self._pointer = pointer
        self._shown = False
        self.failed = False

    def _fail(self, error: Exception) -> None:
        if not self.failed:
            _warn_qt(error)
        self.failed = True
        with suppress(Exception):
            self._pointer.clear()

    def show_point(self, point: Point, label: str = "") -> None:
        if self.failed:
            return
        try:
            self._pointer.show_point(point.x, point.y, label or point.note)
            if point.box is not None:
                self._pointer.show_box(point.box, label or point.note)
            self._shown = True
            self._application.processEvents()
        except Exception as error:
            self._fail(error)

    def glide_to(self, point: Point) -> None:
        """Glide the ghost cursor to the point, then return once it arrived.

        The command runs on Qt's own thread, so the wait pumps the event loop. A bound keeps
        a stuck animation from holding the action back.
        """
        if self.failed:
            return
        try:
            from PySide6.QtCore import Qt

            from localdive.overlay import theme

            layer = self._pointer.glide_to(point.x, point.y)
            if layer is None or layer._glide is None:
                return
            self._shown = True
            arrived = False

            def mark_arrived() -> None:
                nonlocal arrived
                arrived = True

            # Each glide connects once and lets go of the mark when it fired.
            layer.glide_finished.connect(mark_arrived, Qt.ConnectionType.SingleShotConnection)
            deadline = time.monotonic() + theme.GHOST_GLIDE_MS / 1000 + 0.5
            while not arrived and time.monotonic() < deadline:
                self._application.processEvents()
                time.sleep(0.01)
        except Exception as error:
            self._fail(error)

    def show_box(self, box: tuple[int, int, int, int], label: str = "") -> None:
        if self.failed:
            return
        try:
            self._pointer.show_box(box, label)
            self._shown = True
            self._application.processEvents()
        except Exception as error:
            self._fail(error)

    def clear(self) -> None:
        if self.failed:
            return
        try:
            self._pointer.clear()
            self._application.processEvents()
        except Exception as error:
            self._fail(error)

    def set_status(self, status: str) -> None:
        pass

    def ask_confirm(self, prompt: str) -> bool:
        return _ask_terminal(prompt)

    def close(self, linger: bool = True) -> None:
        if self.failed:
            return
        try:
            if linger and self._shown:
                deadline = time.monotonic() + TEMPORARY_POINTER_SECONDS
                while time.monotonic() < deadline:
                    self._application.processEvents()
                    time.sleep(0.02)
            self._pointer.clear()
        except Exception as error:
            self._fail(error)


def _attach_temporary_overlay(runtime: api.Runtime) -> _TemporaryOverlay | None:
    if runtime.overlay is not None or not _display_available():
        return None
    try:
        application = _qt_application()
        from localdive.overlay.pointer import PointerOverlay

        pointer = PointerOverlay()
        pointer.sync_screens()
    except Exception as error:
        _warn_qt(error)
        return None
    overlay = _TemporaryOverlay(application, pointer)
    runtime.overlay = overlay
    return overlay


def _detach_temporary_overlay(
    runtime: api.Runtime,
    overlay: _TemporaryOverlay,
    *,
    linger: bool,
) -> None:
    if runtime.overlay is overlay:
        runtime.overlay = None
    overlay.close(linger=linger)


def _echo_target_box(box: Any) -> None:
    if box is not None:
        typer.echo(f"Target box: {tuple(box)}")


def _ask_terminal(prompt: str) -> bool:
    try:
        return input(f"{prompt} [y/N]: ").strip().lower() in {"y", "yes"}
    except (EOFError, RuntimeError, OSError):
        typer.echo()
        raise ConfirmationUnavailable(
            f"No terminal is connected to answer this question: {prompt}"
        ) from None


def _terminal_confirm(prompt: str) -> bool:
    runtime = api._get_runtime()
    if runtime.overlay is not None:
        return runtime.overlay.ask_confirm(prompt)
    return _ask_terminal(prompt)


_VERBOSE = typer.Option(
    False,
    "--verbose",
    "-v",
    help="Show the plan, every decision, how a control was found, and the time per model call.",
)


def _run_task(
    request: str,
    mode: str,
    config: dict[str, Any],
    *,
    verbose: bool,
    linger: bool,
) -> bool:
    """Run one request with live output. Returns whether a pointer could be drawn."""
    api.configure(config)
    runtime = api._get_runtime()
    print_events(runtime.bus, typer.echo, verbose=verbose)
    said: list[str] = []
    runtime.bus.on("say", lambda **data: said.append(str(data.get("text"))))
    had_overlay = runtime.overlay is not None
    temporary = None if had_overlay else _attach_temporary_overlay(runtime)
    finished = False
    try:
        with _stop_on_interrupt(), api._with_task_confirmer(_terminal_confirm):
            result = api.run_task(request, mode=mode, max_steps=int(config.get("max_steps", 25)))
        _exit_with_error(result)
        summary = str(result.get("summary") or "Done")
        if summary not in said:
            typer.echo(summary)
        finished = True
    finally:
        if temporary is not None:
            _detach_temporary_overlay(runtime, temporary, linger=linger and finished)
    return had_overlay or (temporary is not None and not temporary.failed)


def _task_config(
    profile: str | None, decider: str | None, dry_run: bool, yolo: bool
) -> dict[str, Any]:
    config = profile_config(profile) if profile else load_config()
    if decider is not None:
        if not decider.strip():
            raise typer.BadParameter("decider cannot be empty")
        config["decider"] = decider.strip()
    config["dry_run"] = dry_run
    config["yolo"] = yolo
    return config


@app.command()
def do(
    task: str,
    show: bool = typer.Option(False, "--show", help="Point at what to use and do not click."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Say what would happen. No input."),
    yolo: bool = typer.Option(False, "--yolo", help="Do risky actions without asking."),
    profile: str | None = typer.Option(None, "--profile", help="Use this model profile once."),
    planner: str | None = typer.Option(None, "--planner", help="Planner: decision or llm."),
    decider: str | None = typer.Option(None, "--decider", help="Catalog name or raw Ollama tag."),
    verbose: bool = _VERBOSE,
) -> None:
    """Carry out a task or guide you with live step logs."""
    config = _task_config(profile, decider, dry_run, yolo)
    if planner is not None:
        if planner not in {"decision", "llm"}:
            raise typer.BadParameter("planner must be decision or llm")
        config["planner"] = planner
    drawn = _run_task(task, "show" if show else "do", config, verbose=verbose, linger=show)
    if show and not drawn:
        typer.echo(HEADLESS_POINTER_HINT)


@app.command()
def run(
    request: str,
    dry_run: bool = typer.Option(False, "--dry-run", help="Say what would happen. No input."),
    yolo: bool = typer.Option(False, "--yolo", help="Do risky actions without asking."),
    profile: str | None = typer.Option(None, "--profile", help="Use this model profile once."),
    decider: str | None = typer.Option(None, "--decider", help="Catalog name or raw Ollama tag."),
    verbose: bool = _VERBOSE,
) -> None:
    """Route a request to act, show, answer, or ask."""
    config = _task_config(profile, decider, dry_run, yolo)
    _run_task(request, "auto", config, verbose=verbose, linger=True)


@app.command()
def point(
    what: str,
    dry_run: bool = typer.Option(False, "--dry-run", help="Say what would happen. No input."),
    yolo: bool = typer.Option(False, "--yolo", help="Do risky actions without asking."),
    profile: str | None = typer.Option(None, "--profile", help="Use this model profile once."),
    verbose: bool = _VERBOSE,
) -> None:
    """Point at a screen element without clicking it."""
    config = _task_config(profile, None, dry_run, yolo)
    api.configure(config)
    runtime = api._get_runtime()
    print_events(runtime.bus, typer.echo, verbose=verbose)
    had_overlay = runtime.overlay is not None
    temporary = _attach_temporary_overlay(runtime) if not had_overlay else None
    finished = False
    try:
        typer.echo(f"Locating {what}")
        with _stop_on_interrupt(), logged_run(runtime.bus, f"point at {what}", config):
            result = api.locate(what)
        _exit_with_error(result)
        box = result.get("box")
        located = Point(
            int(result["x"]),
            int(result["y"]),
            box=tuple(box) if box is not None else None,
            note=str(result.get("note") or ""),
        )
        if runtime.overlay is not None:
            runtime.overlay.show_point(located, located.note)
            runtime.overlay.glide_to(located)
        typer.echo(f"Pointed at {located.x},{located.y}")
        _echo_target_box(located.box)
        if not had_overlay and (temporary is None or temporary.failed):
            typer.echo(HEADLESS_POINTER_HINT)
        finished = True
    finally:
        if temporary is not None:
            _detach_temporary_overlay(runtime, temporary, linger=finished)


@app.command()
def logs() -> None:
    """Print the last run for a bug report. Typed text and API keys are left out."""
    try:
        content = log_path().read_text(encoding="utf-8")
    except FileNotFoundError:
        typer.echo('Nothing has been run yet. Try: localdive do "Click the Back button"')
        raise typer.Exit(1) from None
    with suppress(Exception):
        content = redact_text(content, configured_secrets(load_config()))
    typer.echo(content, nl=False)


@app.command()
def mcp(
    http: str | None = typer.Option(
        None, "--http", help="Serve HTTP on this loopback address, for example 127.0.0.1:8765."
    ),
    allow_risky: bool = typer.Option(
        False, "--allow-risky", help="Do risky actions without asking."
    ),
) -> None:
    """Run the MCP server on stdio or loopback HTTP."""
    from localdive.mcp_server import main

    try:
        main(http, allow_risky)
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--http") from None
    except KeyboardInterrupt:
        raise typer.Exit(EXIT_CODES["stopped"]) from None


def system_ram_gb() -> float:
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total_physical / 1024**3
        return 0.0
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (AttributeError, OSError, ValueError):
        return 0.0


def gpu_memory_gb() -> float:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return 0.0
    try:
        result = subprocess.run(
            [executable, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        values: list[float] = []
        for line in result.stdout.splitlines():
            # NVIDIA prints [N/A] for a value it cannot report. Skip that card, not the whole read.
            try:
                value = float(line.strip())
            except ValueError:
                continue
            if math.isfinite(value):
                values.append(value)
        return max(values, default=0.0) / 1024
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0.0


def _computer() -> tuple[float, float, bool]:
    apple = sys.platform == "darwin" and platform.machine() == "arm64"
    return system_ram_gb(), gpu_memory_gb(), apple


def _install(profile: str, *, whole: bool) -> None:
    """Download what is missing, save the profile, and prove that the models work."""
    try:
        chosen = plan(profile, detect_runtimes())
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="PROFILE") from None
    except NoRuntime as error:
        typer.echo(f"{error}\n  Fix: {error.fix}", err=True)
        raise typer.Exit(1) from None
    if chosen.loading:
        typer.echo(chosen.loading, err=True)
        raise typer.Exit(1)
    if chosen.missing and not chosen.pulls:
        typer.echo(
            f"{chosen.server.runtime} does not have every model of {profile}.\n  Fix: {chosen.fix}",
            err=True,
        )
        raise typer.Exit(1)
    with OllamaClient(chosen.server.base_url.removesuffix("/v1")) as client:
        for model in chosen.missing:
            try:
                client.pull(model, _show_download(model))
            except ProviderError as error:
                typer.echo(f"Failed: {describe_error(error)}", err=True)
                typer.echo("  Fix: Run the command again. It goes on where it stopped.", err=True)
                raise typer.Exit(1) from None
    aside = keep_settings(chosen.config)
    if aside is not None:
        typer.echo(f"The old configuration could not be read. It is now {aside}")
    typer.echo(f"Saved {profile} on {chosen.server.runtime} in {save_config(chosen.config)}")
    if whole:
        _report(doctor_checks())
        return
    runtime = api.Runtime(load_config())
    print_events(runtime.bus, typer.echo)
    _report(prove_models(runtime))


def _show_download(model: str) -> Callable[[dict[str, Any]], None]:
    shown: dict[str, int] = {}

    def show(update: dict[str, Any]) -> None:
        part, total = update.get("digest"), update.get("total") or 0
        if not part or total < 50_000_000:  # Small parts are there at once.
            return
        if part not in shown:
            number = f", part {len(shown) + 1}" if shown else ""
            typer.echo(f"Downloading {model}{number} ({total / 1e9:.1f} GB)")
            shown[part] = 0
        tenth = 10 * update.get("completed", 0) // total
        if tenth > shown[part]:
            shown[part] = tenth
            typer.echo(f"  {10 * tenth} %")

    return show


@app.command()
def setup(
    yes: bool = typer.Option(
        False, "--yes", help="Download the models, save the profile and check everything."
    ),
) -> None:
    """Recommend a profile for this computer and install its models with --yes."""
    ram, gpu, apple = _computer()
    profile = recommend_profile(ram, gpu, apple)
    servers = detect_runtimes()
    for server in servers:
        typer.echo(f"Runtime {server.runtime}: {len(server.models)} models at {server.base_url}")
    typer.echo(f"Recommended profile: {profile} ({ram:.1f} GB RAM, {gpu:.1f} GB GPU)")
    if yes:
        _install(profile, whole=True)
        return
    try:
        chosen = plan(profile, servers)
    except NoRuntime as error:
        typer.echo(f"{error}\n  Fix: {error.fix}")
        missing, pulls = models_of(profile_config(profile)), True
    else:
        missing, pulls = chosen.missing, chosen.pulls
        if not missing:
            names = ", ".join(models_of(chosen.config))
            typer.echo(f"It uses {names} on {chosen.server.runtime}. Nothing has to be downloaded.")
        elif chosen.loading:
            typer.echo(chosen.loading)
        elif not pulls:
            typer.echo(f"Missing on {chosen.server.runtime}. {chosen.fix}")
    if pulls:
        for model in missing:
            typer.echo(f"Command: ollama pull {model}")
    typer.echo("Nothing was changed. Run 'localdive setup --yes' to do all of it.")


def _overlay_check() -> Check:
    try:
        if importlib.util.find_spec("PySide6") is None:
            return Check(
                "Overlay",
                "note",
                "The optional extra ui is not installed",
                f"Install localdive[ui] from source: {_INSTALL_URL}",
            )
        if not _display_available():
            return Check("Overlay", "not checked", "Qt needs a display to start")
        _qt_application()
    except Exception as error:
        detail = describe_error(error)
        return Check("Overlay", "fix", f"Qt could not start: {detail}", _qt_fix(detail))
    return Check("Overlay", "ok", "Qt starts")


def _voice_checks(config: dict[str, Any]) -> Iterator[Check]:
    from localdive.voice.setup import VoiceSetup, VoiceUnavailable

    try:
        missing = VoiceSetup(config).missing()
    except VoiceUnavailable as error:
        yield Check("Voice", "fix", describe_error(error))
        return
    names = ", ".join(model.name for model in missing)
    yield Check(
        "Speech models",
        "fix" if missing else "ok",
        f"Missing: {names}" if missing else "Downloaded",
        "Run 'localdive models pull voice'." if missing else "",
    )
    from localdive.voice import audio

    try:
        inputs = [device for device in audio.list_devices() if device.inputs > 0]
        yield Check(
            "Microphone",
            "ok" if inputs else "fix",
            ", ".join(
                f"{device.name} ({device.host_api})"
                + (" [default]" if device.default_input else "")
                for device in inputs
            )
            or "No microphone found",
            ""
            if inputs
            else "Connect a microphone and give the app that runs localdive the microphone "
            "permission.",
        )
        if inputs:
            configured = config.get("listen", {}).get("input_device")
            default = next((device for device in inputs if device.default_input), inputs[0])
            target = configured if configured is not None else default.index
            latency = audio.measure_latency(device=target)
            detail = (
                f"{latency:.1f} ms round trip ({configured})"
                if configured is not None
                else f"{latency:.1f} ms round trip"
            )
            yield Check("Audio latency", "ok", detail)
    except audio.AudioError as error:
        yield Check(
            "Audio devices",
            "fix",
            str(error),
            "Start the audio service (PulseAudio or PipeWire on Linux, WASAPI on Windows), "
            "then check microphone permissions and drivers.",
        )


def _system_checks() -> Iterator[Check]:
    supported = sys.platform in {"win32", "darwin", "linux"}
    yield Check(
        "System",
        "ok" if supported else "fix",
        f"{platform.platform()}, Python {platform.python_version()}, localdive {__version__}",
        "" if supported else "localdive runs on Windows, macOS and Linux.",
    )
    if sys.platform == "linux":
        if os.environ.get("WAYLAND_DISPLAY"):
            desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").casefold().split(":")
            if "gnome" in desktop:
                name = "GNOME"
            elif "kde" in desktop:
                name = "KDE"
            elif set(desktop) & {"sway", "wayfire", "river", "labwc", "wlroots"}:
                name = "wlroots"
            else:
                name = "unknown compositor"
            access = "XWayland only" if os.environ.get("DISPLAY") else "no X display"
            yield Check(
                "Display",
                "note",
                f"Wayland ({name}). Default capture: MSS ({access}). "
                f"Default input: pynput ({access}). Native control not verified.",
                "Choose an X11 session at the login screen.",
            )
        elif os.environ.get("DISPLAY"):
            yield Check("Display", "ok", "X11")
            compositor = x11_compositor_running()
            if compositor is None:
                yield Check(
                    "X11 compositor",
                    "not checked",
                    "Could not determine whether a compositing manager is running",
                )
            elif compositor:
                yield Check("X11 compositor", "ok", "Compositing manager is running")
            else:
                yield Check(
                    "X11 compositor",
                    "note",
                    "No compositing manager is running; the pointer overlay falls "
                    "back to a shaped window",
                    "Install and start a compositing manager such as picom "
                    "(or xcompmgr) for translucent overlay windows.",
                )
        else:
            yield Check("Display", "fix", "No display detected", NO_DESKTOP)
    if sys.platform == "win32":
        import ctypes

        if not ctypes.windll.shell32.IsUserAnAdmin():
            yield Check(
                "Windows input",
                "note",
                "Standard process permissions, so apps that run as administrator ignore localdive",
                "Run localdive elevated only when the target app is elevated.",
            )


def _runtime_checks(config: dict[str, Any], quick: bool) -> Iterator[Check]:
    runtimes = detect_runtimes()
    for runtime in runtimes:
        yield Check(f"Runtime {runtime.runtime}", "ok", ", ".join(runtime.models) or "No models")
    if not runtimes:
        yield Check(
            "Runtime",
            "note",
            "No model server answers at its usual address",
            "Start Ollama, LM Studio, llama.cpp, vLLM or MLX-VLM, or set base_url.",
        )
    if not quick:
        return
    roles = {"brain": config["brain"], "eyes": config.get("eyes"), "decider": None}
    roles["decider"] = resolve_decider(config)
    for role, settings in roles.items():
        if not settings or settings.get("base_url"):
            continue
        name = str(settings.get("model"))
        server = next((item for item in runtimes if item.runtime == settings["runtime"]), None)
        if server is not None and not {name, f"{name}:latest"} & set(server.models):
            yield Check(
                f"Model of the {role}",
                "fix",
                f"{name} is not installed",
                f"Run 'localdive models pull {config.get('profile', 'balanced')}'.",
            )


def doctor_checks(voice: bool = False, quick: bool = False) -> Iterator[Check]:
    yield from _system_checks()
    yield _overlay_check()
    try:
        config = load_config()
    except (OSError, ValueError) as error:
        yield Check(
            "Configuration",
            "fix",
            f"{config_path()} cannot be read: {describe_error(error)}",
            "Correct the file, or run 'localdive setup --yes' to write a new one.",
        )
        return
    yield from _runtime_checks(config, quick)
    runtime = api.Runtime(config)
    print_events(runtime.bus, typer.echo)
    yield from prove(runtime, models=not quick)
    if voice:
        yield from _voice_checks(config)
    else:
        yield Check("Voice", "not checked", "Run 'localdive doctor --voice'")


@app.command()
def doctor(
    voice: bool = typer.Option(
        False, "--voice", help="Also check the speech models and the microphone."
    ),
    quick: bool = typer.Option(False, "--quick", help="Do not ask the models."),
) -> None:
    """Use every part of localdive once and say what works and how to fix the rest."""
    _report(doctor_checks(voice, quick))


def _report(checks: Iterator[Check]) -> None:
    """Print each check as it ends, then what is left to do. Exit code 1 when something is."""
    found: list[Check] = []
    fixes: set[str] = set()
    for check in checks:
        found.append(check)
        typer.echo(f"{check.status.upper()} {check.name}: {check.detail}")
        if check.fix and check.fix not in fixes:
            typer.echo(f"  Fix: {check.fix}")
            fixes.add(check.fix)
    broken = [check.name for check in found if check.status == "fix"]
    unchecked = [check.name for check in found if check.status == "not checked"]
    if unchecked:
        typer.echo(f"Not checked: {', '.join(unchecked)}")
    if broken:
        typer.echo(f"To fix: {', '.join(broken)}")
        raise typer.Exit(1)
    typer.echo("Everything that was checked works.")


@models_app.command("list")
def models_list() -> None:
    """List available profiles and models installed in local runtimes."""
    for name, profile in available_profiles().items():
        verified = all(
            profile[section].get("verified", False) for section in ("brain", "eyes", "stt", "tts")
        )
        typer.echo(
            f"{name}: brain={profile['brain']['model']} eyes={profile['eyes']['model']} "
            f"verified={str(verified).lower()}"
        )
    for runtime in detect_runtimes():
        typer.echo(f"Installed at {runtime.runtime}: {', '.join(runtime.models) or 'no models'}")


def _pull_voice(config: dict[str, Any]) -> None:
    from localdive.voice.models import format_size
    from localdive.voice.setup import VoiceSetup, VoiceUnavailable

    shown: dict[str, int] = {}

    def show(event: dict[str, Any]) -> None:
        if event["phase"] != "download":
            return
        name, total = event["model"], event.get("total")
        if name not in shown:
            size = f" ({format_size(total)})" if total else ""
            typer.echo(f"Downloading {name}{size}")
            shown[name] = 0
        quarter = 4 * event["done"] // total if total else 0
        if quarter > shown[name]:
            shown[name] = quarter
            typer.echo(f"  {25 * quarter} %")

    try:
        VoiceSetup(config).download(on_model=show)
    except VoiceUnavailable as error:
        typer.echo(f"Failed: {describe_error(error)}", err=True)
        raise typer.Exit(1) from None
    typer.echo("The speech models are installed.")


@models_app.command("pull")
def models_pull(
    profile: str = typer.Argument(help="A profile name, or voice for the speech models."),
) -> None:
    """Install, select and check every model of a profile, or install the speech models."""
    if profile == "voice":
        _pull_voice(load_config())
        return
    if profile in available_profiles() and (warning := too_large(profile, *_computer())):
        typer.echo(f"Warning: {warning}")
    _install(profile, whole=False)


@config_app.command("path")
def config_path_command() -> None:
    """Print the configuration file path."""
    typer.echo(str(config_path()))


@config_app.command("show")
def config_show() -> None:
    """Print the effective configuration."""
    import tomli_w

    typer.echo(tomli_w.dumps(redact_secrets(load_config())), nl=False)


def _editor_command() -> list[str]:
    default = "notepad" if sys.platform == "win32" else "vi"
    raw = (os.environ.get("EDITOR") or "").strip() or default
    if sys.platform == "win32":
        parts = shlex.split(raw, posix=False)
        return [
            part[1:-1] if len(part) >= 2 and part[0] == part[-1] and part[0] in {'"', "'"} else part
            for part in parts
        ]
    return shlex.split(raw)


@config_app.command("edit")
def config_edit() -> None:
    """Open the configuration file in your editor."""
    path = config_path()
    if not path.exists():
        config = load_config()
        save_config(config, path)
        typer.echo(
            f"{path} holds only what differs from the {config['profile']} profile. "
            "'localdive config show' prints every setting."
        )
    try:
        editor = _editor_command()
        result = subprocess.run([*editor, str(path)], check=False)
    except (OSError, ValueError) as error:
        typer.echo(describe_error(error), err=True)
        raise typer.Exit(1) from None
    if result.returncode:
        raise typer.Exit(result.returncode)


@app.command()
def version() -> None:
    """Print the localdive version."""
    typer.echo(f"localdive {__version__}")


def main() -> None:
    use_safe_output()
    app(prog_name="localdive")
