"""Command-line entry point for ``sx``.

Commands:

* bare ``sx``      — launch the interactive TUI (needs the ``tui`` extra).
* ``sx list``      — list discovered sessions, grouped by harness then project.
* ``sx show``      — print one session's transcript as Markdown.
* ``sx export``    — write one session's transcript to a Markdown file.
* ``sx delete``    — permanently delete one session, after a preview.
* ``sx orphans``   — list orphaned session files and folders, or delete them.
* ``sx move``      — re-point a project's sessions at a new directory (and,
  with ``--relocate``, move the project directory itself first).
* ``sx memory``    — list, export or delete the memory a harness keeps between
  sessions for a project.
* ``sx harnesses`` — show every known harness and its status.
* ``sx version``   — show the installed version and check GitHub for a newer one.
* ``sx update``    — show (or run) the upgrade command when a newer release exists.

Every command but the TUI needs nothing beyond Python itself, so ``sx``
installed without the ``tui`` extra can still find, read, export and delete
sessions. Its deletes go through the same plan, preview and checks as the TUI's.

When run interactively, ``sx`` checks GitHub at most once a day for a newer
release and prints a one-line notice. Disable with ``--no-update-check`` or
``SX_NO_UPDATE_CHECK=1``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from sx import __version__
from sx import update as update_mod
from sx.export import (
    SessionGoneError,
    default_export_dir,
    export_session,
    load_transcript,
    messages_to_markdown,
    session_gone,
)
from sx.memory import discover_memories, export_memory
from sx.model import BranchMode, Capability, Orphan, Session, SessionDeleteOutcome
from sx.previews import (
    cleanup_summary,
    orphan_phrase,
    orphans_preview,
    partial_delete_notice,
    plain,
    session_preview,
)
from sx.registry import build_registry
from sx.service import DeleteService, MoveService, confirmed_orphans, move_summary
from sx.util import (
    CLAUDE_CONFIG_ENV,
    claude_config_override,
    claude_config_warning,
    human_size,
    sanitize_text,
)

#: Follows the live-session count in a move plan; the TUI says the same.
LIVE_MOVE_WARNING = (
    "moving a session its harness still has open breaks it: the next write "
    "fails, or lands in a header-less fragment at the old path"
)

#: Shown before deleting a session that is in use.
LIVE_DELETE_WARNING = (
    "● LIVE — this session is in use, or was written within the last 90 seconds. "
    "Delete it only if you are sure."
)

#: The shortest start of an id that ``sx show``, ``export`` and ``delete``
#: accept: shorter ones match too easily, and ``delete`` acts on what matches.
MIN_ID_PREFIX = 4

#: What the delete preview says to do to remove the project state as well.
_CLEANUP_HINT = "add --project-state to remove the above as well"


class _Stop(Exception):
    """Ends a command early; the problem has already been reported.

    Attributes:
        code: The exit code to end with.
    """

    def __init__(self, code: int) -> None:
        """Store the exit code."""
        super().__init__(code)
        self.code = code


def _safe(value: object) -> str:
    """Return ``value`` as one line of text that cannot drive the terminal.

    For anything read off disk — titles, ids, paths, and the notes and reasons
    that embed them — on its way to stdout. Newlines are folded into spaces so
    one value cannot pose as several lines of output.

    Args:
        value: The value, or anything ``str()`` turns into it.

    Returns:
        The text, control characters replaced by visible glyphs.
    """
    return sanitize_text(str(value).replace("\n", " "))


def _open_session_caveat(adapter) -> str | None:
    """Return what an adapter says about moving a session it has open.

    ``open_session_caveat`` is optional on adapters, so it is read with
    ``getattr``.

    Args:
        adapter: A harness adapter, or ``None``.

    Returns:
        The sentence, sanitized and with an initial capital, or ``None``.
    """
    caveat = getattr(adapter, "open_session_caveat", None)
    if not isinstance(caveat, str) or not caveat.strip():
        return None
    caveat = _safe(caveat.strip())
    return caveat[:1].upper() + caveat[1:]


def _store_owner(adapter) -> str | None:
    """Return the harness an adapter has handed its store over to, if any.

    ``store_owner`` is optional on adapters, so it is read with ``getattr``;
    one that raises counts as no answer.

    Args:
        adapter: A harness adapter.

    Returns:
        The other harness's display name, sanitized, or ``None``.
    """
    method = getattr(adapter, "store_owner", None)
    if not callable(method):
        return None
    try:
        owner = method()
    except Exception:  # noqa: BLE001 - one adapter must not break the CLI
        return None
    if not isinstance(owner, str) or not owner.strip():
        return None
    return _safe(owner.strip())


def _maybe_notify_update() -> None:
    """Print a one-line upgrade notice to stderr when interactive.

    Cheap and safe: skips entirely when stderr is not a TTY (so piped/scripted
    output stays clean) or the check is opted out, and never raises.
    """
    if not sys.stderr.isatty() or update_mod.opted_out():
        return
    try:
        info = update_mod.check_for_update()
    except Exception:  # noqa: BLE001 - update check must never break the CLI
        return
    if info is not None:
        print(
            f"↑ sx {info.latest} is available (you have {info.current}). Upgrade: {info.command}",
            file=sys.stderr,
        )


def _sort_key(session: Session) -> float:
    """Sort key placing most-recently-modified sessions first (missing last)."""
    return session.modified.timestamp() if session.modified else 0.0


def _fmt_date(session: Session) -> str:
    """Format a session's modified date as ``YYYY-MM-DD`` (or padded blank)."""
    if session.modified:
        return session.modified.strftime("%Y-%m-%d")
    return "          "


def _print_load_errors(errors: list[tuple[str, str]]) -> None:
    """Print any adapter load errors to stderr."""
    for name, err in errors:
        print(f"⚠ adapter {name} failed to load: {err}", file=sys.stderr)


def _registry(args: argparse.Namespace) -> tuple[list, list[tuple[str, str]]]:
    """Return this run's adapter registry, building it on first use.

    ``main`` needs the adapters for their store warnings before a command runs,
    and most commands need them again; caching the result on ``args`` keeps
    that to one instantiation per run.

    Args:
        args: The parsed CLI arguments the registry is cached on.

    Returns:
        ``(adapters, errors)``, as from :func:`sx.registry.build_registry`.
    """
    registry = getattr(args, "registry", None)
    if registry is None:
        registry = build_registry()
        args.registry = registry
    return registry


def _store_lines(method) -> list[str]:
    """Call an adapter's ``store_notes`` or ``store_warnings``, never raising.

    Args:
        method: The bound method to call.

    Returns:
        Its lines, sanitized for the terminal. A check that raises is reported
        as a line of its own rather than aborting the command.
    """
    try:
        return [sanitize_text(str(line)) for line in method()]
    except Exception as exc:  # noqa: BLE001 - one adapter must not break the CLI
        return [f"store check failed: {exc!r}"]


def cmd_list(args: argparse.Namespace) -> int:
    """Handle ``sx list``: print discovered sessions grouped by harness/project.

    Args:
        args: Parsed CLI arguments (uses ``args.harness`` optional filter).

    Returns:
        Process exit code.
    """
    adapters, errors = _registry(args)
    _print_load_errors(errors)

    total = 0
    for adapter in adapters:
        if args.harness and adapter.name != args.harness:
            continue
        if Capability.BROWSE not in adapter.capabilities:
            continue
        if not adapter.available():
            continue

        try:
            sessions = list(adapter.discover())
        except Exception as exc:  # noqa: BLE001 - never let one harness break list
            print(f"⚠ {adapter.display}: discovery failed: {exc!r}", file=sys.stderr)
            continue

        if not sessions:
            continue

        total += len(sessions)
        print(f"\n=== {adapter.display} ({len(sessions)}) ===")

        groups: dict[str, list[Session]] = {}
        for session in sessions:
            key = session.project_path or "(unknown project)"
            groups.setdefault(key, []).append(session)

        for project in sorted(groups):
            sessions_in_project = sorted(groups[project], key=_sort_key, reverse=True)
            flag = "  ⚠ orphan" if any(s.is_orphan for s in sessions_in_project) else ""
            # Projects, ids and titles are all read from the session files.
            print(f"  {_safe(project)}{flag}")
            for session in sessions_in_project:
                count = "?" if session.message_count is None else str(session.message_count)
                short_id = _safe(session.session_id[:8])
                size = human_size(session.size_bytes)
                title = _safe(session.title or "").strip()
                if len(title) > 60:
                    title = title[:57] + "..."
                print(f"    {short_id}  {_fmt_date(session)}  {count:>4} msgs  {size:>9}  {title}")

    if total == 0:
        print("No sessions found.")
    else:
        print(f"\n{total} session(s) across all harnesses.")
    _maybe_notify_update()
    return 0


def cmd_harnesses(args: argparse.Namespace) -> int:
    """Handle ``sx harnesses``: show every known harness and its status.

    After the list come each adapter's notes about where its store was found,
    and its warnings about the store, marked ``⚠``. A harness that handed its
    store over to another one names the owner instead of reading as not
    installed.

    Args:
        args: Parsed CLI arguments (used only to share the run's registry).

    Returns:
        Process exit code.
    """
    _maybe_notify_update()
    adapters, errors = _registry(args)
    _print_load_errors(errors)

    print("Known harnesses:\n")
    width = max([14, *(len(adapter.display) for adapter in adapters)])
    for adapter in adapters:
        installed = adapter.available()
        browsable = Capability.BROWSE in adapter.capabilities
        if not browsable:
            # ``dormant_reason`` is optional on adapters, like ``open_session_caveat``.
            status = f"dormant ({getattr(adapter, 'dormant_reason', None) or 'not yet supported'})"
        elif installed:
            status = "ready"
        elif owner := _store_owner(adapter):
            status = f"store belongs to {owner}"
        else:
            status = "not installed"
        mark = "✓" if (installed and browsable) else ("○" if installed else "·")
        print(f"  {mark} {adapter.display:<{width}} {status}")

    override = claude_config_override()
    if override is not None:
        print(f"\n  Claude Code config home: {override}  ({CLAUDE_CONFIG_ENV})")

    lines: list[str] = []
    for adapter in adapters:
        lines += [f"  {adapter.display}: {note}" for note in _store_lines(adapter.store_notes)]
        lines += [
            f"  ⚠ {adapter.display}: {warning}" for warning in _store_lines(adapter.store_warnings)
        ]
    if lines:
        print()
        print("\n".join(lines))
    return 0


def _print_move_plan(plans: dict, results: dict, adapters: dict) -> tuple[int, int, int]:
    """Print the per-harness plan and return ``(files, fields, relocations)``.

    Printed whatever the flags, ``--yes`` included: the live-session warning
    and each harness's open-session caveat are part of the plan, not of the
    confirmation that ``--yes`` skips.
    """
    files = fields = moves = 0
    for name, plan in plans.items():
        result = results[name]
        adapter = adapters.get(name)
        label = adapter.display if adapter else _safe(name)
        print(f"\n  {label} ({len(plan.sessions)} session(s))")
        caveat = _open_session_caveat(adapter)
        if caveat and plan.sessions:
            print(f"    ⚠ {caveat}")
        for path in result.rewritten:
            print(f"    • re-point {_safe(path)}")
        for src, dst in result.moved:
            print(f"    • move  {_safe(src)}")
            print(f"            → {_safe(dst)}")
        if result.note:
            print(f"    • {_safe(result.note)}")
        if plan.live:
            print(f"    ● {len(plan.live)} live session(s) — {LIVE_MOVE_WARNING}")
        for path, reason in result.refused.items():
            print(f"    ✗ {_safe(path)} — {_safe(reason)}")
        files += len(result.rewritten)
        fields += result.fields_updated
        moves += len(result.moved)
    return files, fields, moves


def _confirm(phrase: str | None = None) -> bool:
    """Ask for confirmation on a TTY, refusing outright when there is none.

    Args:
        phrase: A phrase the user must type exactly, rather than a simple yes.

    Returns:
        True if the user confirmed.
    """
    if not sys.stdin.isatty():
        print(
            "Refusing to proceed without confirmation: not an interactive "
            "terminal. Re-run with --yes.",
            file=sys.stderr,
        )
        return False
    try:
        if phrase:
            return input(f'\nType "{phrase}" to proceed: ').strip() == phrase
        return input("\nProceed? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError, KeyboardInterrupt:
        print()
        return False


def cmd_move(args: argparse.Namespace) -> int:
    """Handle ``sx move``: re-point a project's sessions at a new directory.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code: non-zero when anything was refused, or a dry run
        predicts a refusal — a script must be able to tell a partial move
        before it runs one, not only after.
    """
    old = Path(args.source).expanduser()
    new = Path(args.destination).expanduser()
    for label, path in (("--from", old), ("--to", new)):
        if not path.is_absolute():
            print(f"{label} must be an absolute path: {path}", file=sys.stderr)
            return 2
    if old == new:
        print("--from and --to are the same directory.", file=sys.stderr)
        return 2

    adapters, errors = _registry(args)
    _print_load_errors(errors)
    by_name = {a.name: a for a in adapters}
    service = MoveService(by_name)

    if args.relocate:
        reason = service.check_relocation(old, new)
        if reason is not None:
            print(f"The project directory cannot be moved: {_safe(reason)}", file=sys.stderr)
            return 1

    plans = service.plan(old, new, include_config=args.claude_config)
    if not plans and not args.relocate:
        print(f"No harness has sessions at {old}.")
        return 1

    print(f"Re-point sessions\n  from {old}\n    to {new}")
    if args.relocate:
        print("\n  the project directory itself moves first")
        if service.crosses_devices(old, new):
            print("  crosses filesystems — copies, then deletes the original")

    preview = service.move(plans, dry_run=True)
    files, fields, moves = _print_move_plan(plans, preview, by_name)
    print(
        f"\nTotal: {files} file(s) re-pointed, {fields} recorded path(s) updated, "
        f"{moves} relocation(s)"
    )

    if args.dry_run:
        refused = sum(len(result.refused) for result in preview.values())
        if refused:
            print(f"\nDry run — nothing was changed; {refused} target(s) would be refused.")
            return 1
        print("\nDry run — nothing was changed.")
        return 0

    live = sum(len(plan.live) for plan in plans.values())
    strict = bool(live or args.relocate)
    if not args.yes and not _confirm("MOVE" if strict else None):
        print("Canceled — nothing was changed.")
        return 1

    if args.relocate:
        reason = service.relocate_project(old, new)
        if reason is not None:
            print(f"Nothing was moved — {_safe(reason)}", file=sys.stderr)
            return 1
        print(f"Moved {old} → {new}")

    plans = service.plan(old, new, include_config=args.claude_config)
    if not args.yes and not strict and any(plan.live for plan in plans.values()):
        # Confirmed with a plain yes because nothing was live when the plan was
        # shown; a session that went live at the prompt needs the phrase.
        print(
            "Nothing was moved — a session became active while waiting for "
            "confirmation. Run the move again.",
            file=sys.stderr,
        )
        return 1
    results = service.move(plans)
    print(_safe(move_summary(results)))
    if service.last_log_error:
        print(
            f"⚠ the move happened but was NOT logged — {_safe(service.last_log_error)}",
            file=sys.stderr,
        )
    # Anything refused means the move did not do everything it was asked to,
    # even when the rest succeeded: a script must be able to tell.
    if any(result.refused for result in results.values()):
        return 1
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    """Handle ``sx memory``: list, export or delete project memory.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    memories = discover_memories()
    if args.project:
        wanted = str(Path(args.project).expanduser())
        memories = [m for m in memories if m.project_path == wanted]
    if not memories:
        print("No project memory found." if not args.project else f"No memory for {args.project}.")
        return 1

    current = object()
    for memory in memories:
        if memory.project_path != current:
            current = memory.project_path
            print(f"\n  {_safe(current or '(unknown project)')}")
        # A memory's name and type are model-written frontmatter.
        print(
            f"    {_safe(memory.name[:38]):<38} {_safe(memory.kind):<10} "
            f"from {_safe(memory.origin_label):<18} {human_size(memory.size_bytes):>9}"
        )
    total = sum(m.size_bytes for m in memories)
    print(f"\n{len(memories)} memory file(s) · {human_size(total)}")

    if args.export:
        dest = Path(args.export).expanduser()
        for memory in memories:
            print(f"  exported → {_safe(export_memory(memory, dest))}")

    if not args.delete:
        return 0

    if args.dry_run:
        print("\nWould permanently delete:")
        for memory in memories:
            print(f"  {_safe(memory.path)}")
        print("\nDry run — nothing was changed.")
        return 0

    print(
        "\nMemory is kept between sessions on purpose. Deleting it is permanent, "
        "and the sessions that wrote it will not restore it."
    )
    if not args.yes and not _confirm("DELETE"):
        print("Canceled — nothing was changed.")
        return 1

    adapters, _ = _registry(args)
    service = DeleteService({a.name: a for a in adapters})
    removed = freed = 0
    refused: list[str] = []
    for memory in memories:
        result = service.delete_memory(memory)
        if result.failed:
            refused.append(next(iter(result.refused.values()), "refused"))
            continue
        removed += 1
        freed += result.freed_bytes
    print(f"Deleted {removed} memory file(s) · freed {human_size(freed)}")
    if refused:
        print(f"⚠ {len(refused)} refused ({_safe(refused[0])})", file=sys.stderr)
    return 0 if removed else 1


# --- one session: show, export, delete -------------------------------------


def _discover(adapters, harness: str | None) -> dict[str, list[Session]]:
    """Discover the sessions of every installed, browsable harness.

    Args:
        adapters: The registry's adapters.
        harness: Only this harness, if given.

    Returns:
        Each harness's sessions, by harness name. One whose discovery fails is
        reported on stderr and left out.
    """
    pool: dict[str, list[Session]] = {}
    for adapter in adapters:
        if harness and adapter.name != harness:
            continue
        if Capability.BROWSE not in adapter.capabilities or not adapter.available():
            continue
        try:
            pool[adapter.name] = list(adapter.discover())
        except Exception as exc:  # noqa: BLE001 - one harness must not break the rest
            print(f"⚠ {adapter.display}: discovery failed: {exc!r}", file=sys.stderr)
    return pool


def _find_session(pool: dict[str, list[Session]], wanted: str) -> Session:
    """Find the one session ``wanted`` names: by its id, or the start of it.

    An exact id always wins. Otherwise the start of an id must be at least
    :data:`MIN_ID_PREFIX` characters long and match exactly one session.

    Args:
        pool: The sessions to look in, by harness.
        wanted: What the user typed.

    Returns:
        The session.

    Raises:
        _Stop: Nothing matches (exit code 1), or several sessions do (2).
    """
    sessions = [session for found in pool.values() for session in found]
    matches = [s for s in sessions if s.session_id == wanted]
    if not matches and len(wanted) >= MIN_ID_PREFIX:
        matches = [s for s in sessions if s.session_id.startswith(wanted)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        hint = ""
        if len(wanted) < MIN_ID_PREFIX:
            hint = f"; give at least {MIN_ID_PREFIX} characters of its id"
        print(
            f"No session matches {_safe(wanted)}{hint}. `sx list` shows each session's id.",
            file=sys.stderr,
        )
        raise _Stop(1)
    print(
        f"{len(matches)} sessions match {_safe(wanted)}; give more of the id, or --harness:",
        file=sys.stderr,
    )
    for session in matches[:10]:
        title = _safe(session.title or "").strip()[:50]
        print(
            f"  {_safe(session.harness):<12} {_safe(session.session_id)}  {title}", file=sys.stderr
        )
    if len(matches) > 10:
        print(f"  … and {len(matches) - 10} more", file=sys.stderr)
    raise _Stop(2)


def _lookup(args: argparse.Namespace) -> tuple[Session, dict, dict[str, list[Session]]]:
    """Find the session ``args.session`` names, with the registry it came from.

    Args:
        args: Parsed CLI arguments (uses ``session`` and ``harness``).

    Returns:
        ``(session, adapters by name, every session discovered, by harness)``.

    Raises:
        _Stop: The harness or the session cannot be found, or is ambiguous.
    """
    adapters, errors = _registry(args)
    _print_load_errors(errors)
    by_name = {adapter.name: adapter for adapter in adapters}
    if args.harness and args.harness not in by_name:
        print(
            f"No harness named {_safe(args.harness)}; `sx harnesses` lists them.",
            file=sys.stderr,
        )
        raise _Stop(2)
    pool = _discover(adapters, args.harness)
    return _find_session(pool, args.session), by_name, pool


def _gone(session: Session, *, nothing: str) -> str:
    """Say that ``session`` no longer exists, so nothing was done to it.

    Args:
        session: A session found gone.
        nothing: What was not done: ``"deleted"``, ``"exported"``.

    Returns:
        The message.
    """
    return (
        f"Nothing was {nothing} — the session no longer exists: "
        f"{_safe(session.primary_path)} is gone."
    )


def cmd_show(args: argparse.Namespace) -> int:
    """Handle ``sx show``: print one session's transcript as Markdown.

    The same document ``sx export`` writes, less the time it was exported.
    Everything read off disk is sanitized, so a transcript cannot drive the
    terminal it is printed to.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    session, by_name, _ = _lookup(args)
    adapter = by_name[session.harness]
    try:
        transcript = load_transcript(adapter, session)
    except Exception as exc:  # noqa: BLE001 - a broken file must not end in a traceback
        print(f"Could not read the session: {_safe(repr(exc))}", file=sys.stderr)
        return 1
    if not (transcript.current or transcript.branched) and session_gone(adapter, session):
        print(_gone(session, nothing="shown"), file=sys.stderr)
        return 1
    mode = BranchMode(args.branches)
    markdown = messages_to_markdown(
        session, transcript.messages(mode), branches=transcript.describe(mode), exported=False
    )
    print(markdown, end="")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """Handle ``sx export``: write one session's transcript to a Markdown file.

    The file never overwrites another: a name already taken gets a number.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    session, by_name, _ = _lookup(args)
    dest = Path(args.dir).expanduser() if args.dir else None
    try:
        path = export_session(
            by_name[session.harness], session, dest, mode=BranchMode(args.branches)
        )
    except SessionGoneError:
        print(_gone(session, nothing="exported"), file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - a broken file must not end in a traceback
        print(f"Export failed: {_safe(repr(exc))}", file=sys.stderr)
        return 1
    print(f"Exported → {_safe(path)}")
    return 0


def _cleanup_kept(plan) -> str | None:
    """Say why ``--project-state`` cannot remove the project's state, if it cannot.

    Args:
        plan: The delete's :class:`~sx.model.SessionDeletePlan`.

    Returns:
        The end of a sentence starting "project state kept — ", or ``None``
        when the state is offered, or there is none to keep.
    """
    if plan.offers_cleanup or not plan.leftovers:
        return None
    if plan.remaining is None:
        return "not every harness could be checked for other sessions in this project."
    return f"{plan.remaining} other session(s) still use this project."


def cmd_delete(args: argparse.Namespace) -> int:
    """Handle ``sx delete``: permanently delete one session, after a preview.

    The same plan, preview and checks as the TUI's ``d``, from
    :class:`~sx.service.DeleteService`:

    * the preview lists everything that goes, everything refused, and the
      project state kept;
    * a live session needs the phrase ``DELETE``, any other a plain yes
      (``--yes`` skips the question; without a terminal it is required);
    * ``--export-first`` writes the archive before the delete, and a failed
      export stops it;
    * after the confirmation the session is checked again: one deleted
      elsewhere, or turned live, is left alone;
    * the project state goes only with ``--project-state``, only for the
      project's last session, and only if it is still the last when the delete
      is done.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code: ``0`` when everything asked for was done; ``1`` when
        anything was refused, kept or canceled, or a dry run predicts it would
        be; ``2`` when the session named is ambiguous.
    """
    session, by_name, pool = _lookup(args)
    adapter = by_name[session.harness]
    service = DeleteService(by_name)
    if service.session_gone(session):
        print(_gone(session, nothing="deleted"), file=sys.stderr)
        return 1
    plan = service.plan_session_delete(session, pool)
    hint = "--project-state removes the above as well" if args.project_state else _CLEANUP_HINT
    print(plain(session_preview(plan, by_name, cleanup_hint=hint)).rstrip("\n"))
    if plan.live:
        print(f"\n{LIVE_DELETE_WARNING}")
    if caveat := _open_session_caveat(adapter):
        print(f"⚠ {caveat}")
    kept = _cleanup_kept(plan) if args.project_state else None
    if kept:
        print(f"\n--project-state: project state kept — {kept}")
    dest = Path(args.dir).expanduser() if args.dir else default_export_dir()
    if args.export_first:
        print(f"\nExports it to {_safe(dest)} first; if that fails, nothing is deleted.")

    if args.dry_run:
        print("\nDry run — nothing was changed.")
        return 1 if plan.preview.refused or kept else 0
    if not args.yes and not _confirm("DELETE" if plan.live else None):
        print("Canceled — nothing was changed.")
        return 1

    if args.export_first:
        # Read again now, so the archive holds everything written until the
        # delete; a session gone meanwhile has nothing left to archive.
        if service.session_gone(session):
            print(_gone(session, nothing="deleted"), file=sys.stderr)
            return 1
        try:
            path = export_session(adapter, session, dest, mode=BranchMode(args.branches))
        except SessionGoneError:
            print(_gone(session, nothing="deleted"), file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001 - any failure stops the delete
            print(f"Export failed, so nothing was deleted: {_safe(repr(exc))}", file=sys.stderr)
            return 1
        print(f"Exported → {_safe(path)}")

    outcome = service.finish_session_delete(plan, cleanup=args.project_state)
    return _report_session_delete(session, outcome, cleanup_kept=bool(kept))


def _report_session_delete(
    session: Session, outcome: SessionDeleteOutcome, *, cleanup_kept: bool
) -> int:
    """Say what a confirmed session delete did, and return the exit code.

    Args:
        session: The session.
        outcome: What :meth:`~sx.service.DeleteService.finish_session_delete` did.
        cleanup_kept: Whether ``--project-state`` was asked for but could not be
            offered, as the preview said.

    Returns:
        ``0`` when everything asked for was done, ``1`` otherwise.
    """
    if outcome.gone:
        print(_gone(session, nothing="deleted"), file=sys.stderr)
        return 1
    if outcome.became_live:
        print(
            "Nothing was deleted — the session became active while waiting for "
            "confirmation. Run the delete again to confirm it as a live session.",
            file=sys.stderr,
        )
        return 1
    result = outcome.result
    code = 0
    if result.failed:
        reason = next(iter(result.refused.values()), "unknown reason")
        print(f"Nothing was deleted — {_safe(result.summary())} ({_safe(reason)})", file=sys.stderr)
        code = 1
    elif result.refused:
        print(partial_delete_notice(session, result), file=sys.stderr)
        code = 1
    else:
        print(f"Deleted: {_safe(result.summary())}")
    for path, reason in result.refused.items():
        print(f"  ✗ {_safe(path)} — {_safe(reason)}", file=sys.stderr)

    if outcome.cleanup_kept:
        print(f"Project state kept — {outcome.cleanup_kept}", file=sys.stderr)
        code = 1
    elif outcome.cleanup:
        print(_safe(cleanup_summary(outcome.cleanup)))
        for res in outcome.cleanup.values():
            for path, reason in res.refused.items():
                print(f"  ✗ {_safe(path)} — {_safe(reason)}", file=sys.stderr)
                code = 1
    elif cleanup_kept:
        code = 1
    if outcome.log_error:
        print(
            f"⚠ the delete happened but was NOT logged — {_safe(outcome.log_error)}",
            file=sys.stderr,
        )
    return code


# --- orphans ---------------------------------------------------------------


def _print_orphans(orphans: list[Orphan], by_name: dict) -> None:
    """List orphans one per line: harness, kind, size, and why.

    Args:
        orphans: The orphans.
        by_name: Adapters by name, for display names.
    """
    names = [by_name[o.harness].display if o.harness in by_name else o.harness for o in orphans]
    width = max(len(name) for name in names)
    for name, orphan in zip(names, orphans, strict=True):
        print(
            f"  {_safe(name):<{width}}  {orphan.kind.value:<13}  "
            f"{human_size(orphan.size_bytes):>9}  {_safe(orphan.reason)}"
        )
    total = sum(orphan.size_bytes for orphan in orphans)
    print(
        f"\n{len(orphans)} orphan(s) · {human_size(total)} reclaimable. "
        "See what deleting them would do: sx orphans --delete --dry-run"
    )


def cmd_orphans(args: argparse.Namespace) -> int:
    """Handle ``sx orphans``: list orphaned session files and folders, or delete them.

    ``--delete`` takes every orphan listed (``--harness`` narrows the list),
    after the TUI's own preview: what goes, what each folder holds, and what
    the guards will refuse. Several orphans, or one that removes more than one
    path, need the phrase ``DELETE <n>``. Only what the preview showed as
    removable is deleted, and each orphan is checked again as it goes: anything
    that changed since the scan is refused.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code: ``1`` when anything was refused or canceled, or a dry
        run predicts a refusal.
    """
    adapters, errors = _registry(args)
    _print_load_errors(errors)
    by_name = {adapter.name: adapter for adapter in adapters}
    service = DeleteService(by_name)
    orphans = [
        orphan
        for orphan in service.collect_orphans()
        if not args.harness or orphan.harness == args.harness
    ]
    if not orphans:
        print("No orphans found.")
        return 0
    if not args.delete:
        _print_orphans(orphans, by_name)
        return 0

    previews = [(orphan, service.preview_orphan(orphan)) for orphan in orphans]
    print(plain(orphans_preview(previews)).rstrip("\n"))
    caveats = (_open_session_caveat(by_name.get(orphan.harness)) for orphan in orphans)
    for caveat in dict.fromkeys(caveat for caveat in caveats if caveat):
        print(f"⚠ {caveat}")
    if args.dry_run:
        print("\nDry run — nothing was changed.")
        return 1 if any(result.refused for _, result in previews) else 0
    if not args.yes and not _confirm(orphan_phrase(previews)):
        print("Canceled — nothing was changed.")
        return 1

    deleted = partly = freed = 0
    failed: list[str] = []
    stayed: dict[Path, str] = {}
    log_error: str | None = None
    for target, shown in confirmed_orphans(previews):
        result = service.delete_orphan(target, refused=shown)
        log_error = log_error or service.last_log_error
        stayed.update(result.refused)
        if result.failed:
            failed.append(next(iter(result.refused.values()), "refused"))
            continue
        freed += result.freed_bytes
        if result.refused:
            partly += 1
        else:
            deleted += 1

    if not deleted and not partly:
        done = "Nothing was deleted"
    elif not partly:
        done = f"Deleted {deleted} orphan(s)"
    elif deleted:
        done = f"Deleted {deleted} orphan(s) whole and {partly} in part"
    else:
        done = f"Deleted {partly} orphan(s) in part"
    if failed:
        done += f" · {len(failed)} refused"
    if deleted or partly:
        done += f" · freed {human_size(freed)}"
    print(done, file=sys.stderr if stayed else sys.stdout)
    if stayed:
        print(f"{len(stayed)} path(s) stayed on disk:", file=sys.stderr)
        for path, reason in stayed.items():
            print(f"  ✗ {_safe(path)} — {_safe(reason)}", file=sys.stderr)
    if log_error:
        print(f"⚠ the delete happened but was NOT logged — {_safe(log_error)}", file=sys.stderr)
    return 1 if stayed else 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the ``sx`` command."""
    parser = argparse.ArgumentParser(
        prog="sx",
        description="Browse and delete AI coding-harness sessions from the terminal.",
    )
    parser.add_argument("--version", action="version", version=f"sx {__version__}")
    parser.add_argument(
        "--no-update-check",
        action="store_true",
        help="Skip the once-a-day check for a newer release on GitHub.",
    )
    sub = parser.add_subparsers(dest="command")

    p_list = sub.add_parser("list", help="List discovered sessions.")
    p_list.add_argument(
        "--harness",
        help="Only list sessions from this harness (e.g. claude, codex, gemini).",
    )
    p_list.set_defaults(func=cmd_list)

    def session_args(parser: argparse.ArgumentParser, *, branches: BranchMode) -> None:
        """Add the arguments every command acting on one session takes."""
        parser.add_argument(
            "session",
            metavar="SESSION",
            help=f"The session's id, or its first {MIN_ID_PREFIX}+ characters (sx list).",
        )
        parser.add_argument("--harness", help="Only look in this harness, when an id is ambiguous.")
        parser.add_argument(
            "--branches",
            choices=[mode.value for mode in BranchMode],
            default=branches.value,
            help=(
                "For a session that branched (Pi, Oh My Pi): the current branch, "
                "followed by the other branches (appendix), or the whole tree in "
                f"the order it was written. Default: {branches.value}."
            ),
        )

    p_show = sub.add_parser("show", help="Print a session's transcript as Markdown.")
    session_args(p_show, branches=BranchMode.CURRENT)
    p_show.set_defaults(func=cmd_show)

    p_export = sub.add_parser(
        "export",
        help="Export a session's transcript to a Markdown file.",
        description="Write a session's transcript to a Markdown file; it never overwrites one.",
    )
    session_args(p_export, branches=BranchMode.CURRENT)
    p_export.add_argument(
        "--dir", metavar="DIR", help="Where to write it (default: ./session-exports)."
    )
    p_export.set_defaults(func=cmd_export)

    p_delete = sub.add_parser(
        "delete",
        help="Permanently delete a session, after a preview.",
        description=(
            "Show everything deleting a session would remove, refuse and keep, "
            "then delete it once confirmed: a plain yes, or the phrase DELETE "
            "for a session in use. There is no undo. Exits 1 if anything is "
            "refused or kept."
        ),
    )
    session_args(p_delete, branches=BranchMode.TREE)
    p_delete.add_argument(
        "--export-first",
        action="store_true",
        help="Export the transcript first (as --branches says); nothing is deleted if that fails.",
    )
    p_delete.add_argument(
        "--dir", metavar="DIR", help="Where --export-first writes (default: ./session-exports)."
    )
    p_delete.add_argument(
        "--project-state",
        action="store_true",
        help=(
            "Also remove the project's own state (its memory, settings, store "
            "folder) — only when this is the project's last session."
        ),
    )
    p_delete.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the preview and stop; exit 1 if any of it would be refused or kept.",
    )
    p_delete.add_argument(
        "--yes",
        action="store_true",
        help="Skip the confirmation, the typed DELETE for a live session included.",
    )
    p_delete.set_defaults(func=cmd_delete)

    p_orphans = sub.add_parser(
        "orphans",
        help="List orphaned session files and folders, or delete them.",
        description=(
            "List what harnesses left behind: folders of projects that no longer "
            "exist, empty files, stale artifacts. --delete deletes every orphan "
            "listed, after a preview and a confirmation."
        ),
    )
    p_orphans.add_argument("--harness", help="Only this harness's orphans.")
    p_orphans.add_argument(
        "--delete", action="store_true", help="Delete every orphan listed, after a preview."
    )
    p_orphans.add_argument(
        "--dry-run",
        action="store_true",
        help="With --delete: show the preview and stop; exit 1 if any of it would be refused.",
    )
    p_orphans.add_argument(
        "--yes", action="store_true", help="With --delete: skip the confirmation."
    )
    p_orphans.set_defaults(func=cmd_orphans)

    p_move = sub.add_parser(
        "move",
        help="Re-point a project's sessions at a new directory.",
        description=(
            "Tell every harness that a project now lives somewhere else. Use "
            "--relocate when the directory has not been moved yet and sx should "
            "move it too. Reversible: run the inverse move to undo."
        ),
    )
    p_move.add_argument(
        "--from",
        dest="source",
        required=True,
        metavar="PATH",
        help="The project directory the sessions currently point at.",
    )
    p_move.add_argument(
        "--to",
        dest="destination",
        required=True,
        metavar="PATH",
        help="The project directory they should point at instead.",
    )
    p_move.add_argument(
        "--relocate",
        action="store_true",
        help="Move the project directory itself first, then re-point the sessions.",
    )
    p_move.add_argument(
        "--dry-run",
        action="store_true",
        help="Show exactly what would change and stop; exit 1 if any of it would be refused.",
    )
    p_move.add_argument(
        "--claude-config",
        action="store_true",
        help=(
            "Also re-point Claude's own project state (the .claude.json trust "
            "and allowedTools entry, and history.jsonl)."
        ),
    )
    p_move.add_argument("--yes", action="store_true", help="Skip the interactive confirmation.")
    p_move.set_defaults(func=cmd_move)

    p_memory = sub.add_parser(
        "memory",
        help="List, export or delete project memory.",
        description=(
            "Project memory is what a harness keeps between sessions for a "
            "directory — facts, corrections, ongoing state. It belongs to the "
            "project rather than to any conversation, so deleting a session "
            "never removes it."
        ),
    )
    p_memory.add_argument(
        "--project", metavar="PATH", help="Only memories for this project directory."
    )
    p_memory.add_argument("--export", metavar="DIR", help="Copy every listed memory into DIR.")
    p_memory.add_argument(
        "--delete", action="store_true", help="Permanently delete every listed memory."
    )
    p_memory.add_argument(
        "--dry-run", action="store_true", help="Show what --delete would remove and stop."
    )
    p_memory.add_argument("--yes", action="store_true", help="Skip the interactive confirmation.")
    p_memory.set_defaults(func=cmd_memory)

    p_harnesses = sub.add_parser("harnesses", help="Show all known harnesses and status.")
    p_harnesses.set_defaults(func=cmd_harnesses)

    p_tui = sub.add_parser(
        "tui", help="Launch the interactive TUI (the default; needs the tui extra)."
    )
    p_tui.set_defaults(func=cmd_tui)

    p_version = sub.add_parser(
        "version", help="Show the installed version and check for a newer one."
    )
    p_version.set_defaults(func=cmd_version)

    p_update = sub.add_parser(
        "update", help="Show (or run) the upgrade command if a newer release exists."
    )
    p_update.add_argument(
        "--run", action="store_true", help="Run the upgrade command instead of printing it."
    )
    p_update.set_defaults(func=cmd_update)

    return parser


#: The packages the TUI needs. They come with the ``tui`` extra, and nothing
#: outside :mod:`sx.tui` may import them (ruff's TID251 enforces it).
_TUI_PACKAGES = frozenset({"textual", "rich"})


def _tui_missing(exc: ImportError) -> bool:
    """Return True if ``exc`` means the ``tui`` extra is not installed.

    Only a missing Textual or Rich counts: any other import error is a fault in
    the TUI itself, and must not be passed off as a missing extra.

    Args:
        exc: The error raised importing the TUI.

    Returns:
        Whether the module that could not be imported is Textual or Rich.
    """
    return (exc.name or "").partition(".")[0] in _TUI_PACKAGES


def tui_hint() -> str:
    """Say how to get the interactive browser, and what works without it.

    Returns:
        A few lines for stderr.
    """
    spec = f'"sx[tui] @ git+{update_mod.GIT_URL}"'
    return (
        "The interactive browser is not installed: it needs Textual, which comes "
        "with the optional `tui` extra.\n"
        f"  run it:        uvx --from {spec} sx\n"
        f"  install it:    uv tool install --force {spec}\n"
        "  from a clone:  uv run --extra tui sx\n"
        "Everything else works without it: sx list, show, export, delete, orphans, "
        "move and memory (see sx --help)."
    )


def cmd_tui(args: argparse.Namespace) -> int:
    """Handle ``sx tui`` and bare ``sx``: launch the interactive browser.

    Without the ``tui`` extra there is no browser to launch; the user is told
    how to get it instead of being shown a traceback.

    Args:
        args: Parsed CLI arguments (unused).

    Returns:
        Process exit code: ``1`` when the ``tui`` extra is not installed.
    """
    try:
        from sx.tui.app import run_app
    except ImportError as exc:
        if not _tui_missing(exc):
            raise
        print(tui_hint(), file=sys.stderr)
        return 1
    return run_app(check_updates=not update_mod.opted_out())


def cmd_version(args: argparse.Namespace) -> int:
    """Handle ``sx version``: show installed version and the latest release.

    Args:
        args: Parsed CLI arguments (unused).

    Returns:
        Process exit code.
    """
    current = update_mod.current_version()
    print(f"sx {current}")
    if update_mod.opted_out():
        print("(update check disabled via SX_NO_UPDATE_CHECK)")
        return 0
    latest = update_mod.fetch_latest_version()
    if latest is None:
        print("Latest release: unknown (no release published yet, or offline).")
    elif update_mod.is_newer(latest, current):
        print(f"Latest release: {latest} — upgrade with: {update_mod.UPGRADE_COMMAND}")
    else:
        print(f"Latest release: {latest} — you are up to date.")
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    """Handle ``sx update``: report or run the upgrade when one is available.

    Args:
        args: Parsed CLI arguments (uses ``args.run``).

    Returns:
        Process exit code.
    """
    info = update_mod.check_for_update(force=True)
    if info is None:
        print("sx is up to date (or the latest release could not be determined).")
        return 0
    print(f"sx {info.latest} is available (you have {info.current}).")
    if not args.run:
        print(f"Upgrade with: {info.command}")
        print("Or re-run with --run to execute it now.")
        return 0
    print(f"Running: {info.command}")
    try:
        completed = subprocess.run(info.command.split(), check=False)
    except OSError as exc:
        print(f"Could not run upgrade: {exc}", file=sys.stderr)
        return 1
    return completed.returncode


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``sx`` console script.

    Args:
        argv: Optional explicit argument vector (defaults to ``sys.argv``).

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    warning = claude_config_warning()
    if warning:
        print(f"⚠ {warning}", file=sys.stderr)
    # `sx harnesses` lists these itself, after its table; printing them here
    # too would show every warning twice.
    if getattr(args, "command", None) != "harnesses":
        for adapter in _registry(args)[0]:
            for line in _store_lines(adapter.store_warnings):
                print(f"⚠ {adapter.display}: {line}", file=sys.stderr)

    # A global --no-update-check disables the check for this run (and any
    # subprocess) by setting the same env var users can set permanently.
    if getattr(args, "no_update_check", False):
        import os

        os.environ["SX_NO_UPDATE_CHECK"] = "1"

    # Bare `sx` launches the interactive TUI.
    if not getattr(args, "command", None):
        return cmd_tui(args)

    try:
        return args.func(args)
    except _Stop as stop:
        return stop.code


if __name__ == "__main__":
    raise SystemExit(main())
