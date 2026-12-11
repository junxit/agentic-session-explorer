"""What a confirmation shows before something is deleted.

The TUI and the command line confirm the same deletions, so they show the same
preview, built once here. A preview is a list of :data:`Run` pieces of text,
each with the Rich style the TUI shows it in: the TUI turns them into a styled
``Text``, and the command line prints the text alone. Styles are plain strings
and nothing here imports Rich, so the command line works without the ``tui``
extra.

A preview must never understate what a confirmation is about to destroy: it
lists every path the delete would remove, the work it does that has no path
(database rows, prompt-history rows), and everything it would refuse. It also
states what is **kept**: a project's memory outlives its conversations, and
silently leaving it behind is how it ends up orphaned with nothing pointing at
it. Every value read off disk — a title, a path, a reason, a note — is
sanitized on its way in and folded onto one line, so a session can neither
drive the terminal nor pose as extra lines through its preview.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sx.model import DeleteResult, Orphan, ProjectLeftovers, Session, SessionDeletePlan
from sx.util import human_size, is_under, sanitize_text

#: A piece of preview text, and the Rich style the TUI shows it in, if any.
Run = tuple[str, str | None]

#: How many leftover paths a delete preview lists per harness.
LEFTOVER_PATHS_SHOWN = 8
#: How many paths a notice names before it only counts the rest.
PATHS_NAMED = 3
#: How many deletable orphans the delete-all confirmation lists the paths of.
ORPHANS_LISTED = 20


def safe(value: object) -> str:
    """Return ``value`` as one line of text that cannot drive the terminal.

    Args:
        value: The value, or anything ``str()`` turns into it.

    Returns:
        The text, newlines folded into spaces and control characters replaced
        by visible glyphs.
    """
    return sanitize_text(str(value).replace("\n", " "))


def plain(runs: list[Run]) -> str:
    """Return a preview's text without its styles.

    Args:
        runs: The preview.

    Returns:
        Its text, as the command line prints it.
    """
    return "".join(text for text, _ in runs)


def _files(path: Path) -> list[Path] | None:
    """Return every file under a directory, or ``None`` if it cannot be listed."""
    try:
        return [p for p in path.rglob("*") if p.is_file()]
    except OSError:
        return None


def contents_summary(path: Path) -> str:
    """Describe what a directory about to be deleted holds.

    Deleting an orphaned folder is recursive, so the confirmation must say what
    is inside it — transcripts and memory files in particular are easy to
    destroy unknowingly when a folder is labeled merely "orphan".

    Args:
        path: The target about to be deleted.

    Returns:
        ``"contains …"`` or ``"(empty directory)"``, or ``""`` for anything that
        is not a readable directory.
    """
    if not path.is_dir():
        return ""
    files = _files(path)
    if files is None:
        return ""
    if not files:
        return "(empty directory)"
    transcripts = [p for p in files if p.suffix == ".jsonl"]
    memory = [p for p in files if p.suffix == ".md" and "memory" in p.parts]
    bits = [f"{len(files)} file(s)"]
    if transcripts:
        bits.append(f"{len(transcripts)} transcript(s)")
    if memory:
        bits.append(f"{len(memory)} MEMORY file(s)")
    return "contains " + ", ".join(bits)


def leftover_summary(path: Path, plan: ProjectLeftovers, session: Session) -> str:
    """Describe what one leftover path holds, for the last-session preview.

    The memory count comes from the adapter's own list rather than from file
    names, and the session being deleted is called out when its files are
    inside: those go whether or not the project state does.

    Args:
        path: One of ``plan.paths``.
        plan: The harness's project-scoped state.
        session: The session being deleted.

    Returns:
        ``"contains …"`` or ``"(empty directory)"``, or ``""`` for anything that
        is not a readable directory.
    """
    if not path.is_dir():
        return ""
    files = _files(path)
    if files is None:
        return ""
    if not files:
        return "(empty directory)"
    bits = [f"{len(files)} file(s)"]
    transcripts = sum(1 for p in files if p.suffix == ".jsonl")
    if transcripts:
        bits.append(f"{transcripts} transcript(s)")
    memory = sum(1 for p in plan.memory_files if is_under(str(p), path))
    if memory:
        bits.append(f"{memory} memory file(s)")
    line = "contains " + ", ".join(bits)
    if any(is_under(str(p), path) for p in session.paths):
        line += " — this session's files among them"
    return line


def leftovers_label(leftovers: dict[str, ProjectLeftovers], adapters: dict) -> str:
    """Name what removing the project state would remove, as the preview lists it.

    Named after what is actually there: a Pi session folder is neither memory
    nor settings.

    Args:
        leftovers: Project-scoped state, per harness.
        adapters: Adapters by name, for display names.

    Returns:
        ``"Also remove the … project state listed above (…)"``.
    """
    names = [adapters[name].display if name in adapters else name for name in leftovers]
    owners = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    paths = sum(len(plan.paths) for plan in leftovers.values())
    memory = sum(len(plan.memory_files) for plan in leftovers.values())
    notes = sum(len(plan.config_notes) for plan in leftovers.values())
    bits: list[str] = []
    if paths:
        size = sum(plan.size_bytes for plan in leftovers.values())
        bits.append(f"{paths} path(s), {human_size(size)}")
    if memory:
        bits.append(f"{memory} memory file(s)")
    if notes:
        bits.append(f"{notes} settings or history entry(s)")
    return f"Also remove the {owners} project state listed above ({', '.join(bits)})"


def _leftover_runs(
    name: str, plan: ProjectLeftovers, session: Session, adapters: dict
) -> list[Run]:
    """List one harness's project-scoped state in a delete preview.

    Each path is named, with what it holds; then the memory documents and the
    settings the cleanup would edit.

    Args:
        name: The harness's name.
        plan: Its project-scoped state.
        session: The session being deleted.
        adapters: Adapters by name, for display names.

    Returns:
        The preview's lines for this harness.
    """
    adapter = adapters.get(name)
    runs: list[Run] = [(f"  {adapter.display if adapter else safe(name)}\n", "bold")]
    for path in plan.paths[:LEFTOVER_PATHS_SHOWN]:
        kind = "folder" if path.is_dir() else "file"
        runs.append((f"    • {kind} {safe(path)}\n", None))
        summary = leftover_summary(path, plan, session)
        if summary:
            runs.append((f"        {summary}\n", "dim"))
    hidden = len(plan.paths) - LEFTOVER_PATHS_SHOWN
    if hidden > 0:
        runs.append((f"    … and {hidden} more path(s)\n", "dim"))
    if plan.memory_files:
        names = ", ".join(safe(path.name) for path in plan.memory_files[:5])
        more = " …" if len(plan.memory_files) > 5 else ""
        runs.append((f"    • {len(plan.memory_files)} memory file(s): {names}{more}\n", None))
    for note in plan.config_notes:
        runs.append((f"    • {safe(note)}\n", None))
    return runs


def session_preview(plan: SessionDeletePlan, adapters: dict, *, cleanup_hint: str) -> list[Run]:
    """Preview deleting a session: what goes, what is refused, and what is kept.

    Args:
        plan: The delete's plan.
        adapters: Adapters by name, for display names.
        cleanup_hint: How to ask for the project state to go too, when this is
            the project's last session — the TUI's checkbox, the command line's
            flag.

    Returns:
        The preview.
    """
    session, result = plan.session, plan.preview
    title = (session.title or session.session_id).replace("\n", " ").strip()
    runs: list[Run] = [
        (f"{safe(title)}\n", "bold"),
        (f"{safe(session.harness)} · {safe(session.project_path or '(unknown)')}\n\n", "dim"),
    ]
    for path in result.removed:
        runs.append((f"  • {safe(path)}\n", None))
    if result.note:
        runs.append((f"  • {safe(result.note)}\n", "bold yellow"))
    if not result.removed and not result.note:
        runs.append(("Nothing to remove.\n", "yellow"))

    runs.append(
        (f"\nTotal: {len(result.removed)} path(s), {human_size(result.freed_bytes)}", "bold")
    )
    cascade = len(result.removed) - 1
    if cascade > 0:
        runs.append((f"  (includes {cascade} correlated file(s))", "dim"))

    if result.refused:
        runs.append((f"\n\n{len(result.refused)} target(s) will be refused:\n", "red"))
        for path, reason in list(result.refused.items())[:5]:
            runs.append((f"  ✗ {safe(path)} — {safe(reason)}\n", "red"))

    if plan.leftovers:
        runs.append(("\n\nThis project also has:\n", "bold"))
        for name, leftovers in plan.leftovers.items():
            runs.extend(_leftover_runs(name, leftovers, session, adapters))
        if plan.remaining is None:
            uncounted = (
                "  kept — not every harness could be checked for other sessions in this project\n"
            )
            runs.append((uncounted, "yellow"))
        elif plan.remaining > 0:
            runs.append(
                (f"  kept — {plan.remaining} other session(s) still use this project\n", "green")
            )
        else:
            runs.append(
                (f"  this is the LAST session for this project; {cleanup_hint}\n", "yellow")
            )
    return runs


def _contents_runs(path: Path) -> list[Run]:
    """Say what a directory about to be deleted holds, as one dimmed line."""
    summary = contents_summary(path)
    return [(f"      {summary}\n", "dim")] if summary else []


def orphans_preview(previews: list[tuple[Orphan, DeleteResult]]) -> list[Run]:
    """Preview deleting one orphan, or many.

    Built from the dry runs of the exact orphans the confirmation will delete,
    so the totals reflect what the guards will actually allow rather than the
    orphans' own reported sizes. What the delete will refuse is shown with why,
    a path inside an otherwise deletable orphan included; past the first
    :data:`ORPHANS_LISTED` deletable orphans, one line counts the orphans and
    paths not listed.

    Args:
        previews: Each orphan with its dry run; at least one.

    Returns:
        The preview.
    """
    runs: list[Run] = []
    if len(previews) == 1:
        [(orphan, result)] = previews
        runs.append((f"{safe(orphan.reason)}\n", "bold"))
        runs.append((f"{safe(orphan.harness)} · {orphan.kind.value}\n\n", "dim"))
        for path in result.removed:
            runs.append((f"  • {safe(path)}\n", None))
            runs.extend(_contents_runs(path))
        runs.append((f"\nTotal: {human_size(result.freed_bytes)}", "bold"))
        if result.refused:
            runs.append(("\n\nThis will be REFUSED:\n", "red"))
            for path, reason in result.refused.items():
                runs.append((f"  ✗ {safe(path)} — {safe(reason)}\n", "red"))
        return runs

    deletable = [(o, r) for o, r in previews if not r.failed]
    refused = [(o, r) for o, r in previews if r.failed]
    total = sum(r.freed_bytes for _, r in deletable)
    listed, unlisted = deletable[:ORPHANS_LISTED], deletable[ORPHANS_LISTED:]

    runs.append((f"Delete ALL {len(previews)} orphan(s)\n", "bold"))
    runs.append((f"{len(deletable)} deletable · {human_size(total)} reclaimable\n", "dim"))
    for _, result in listed:
        for path in result.removed:
            runs.append((f"  • {safe(path)}\n", None))
            runs.extend(_contents_runs(path))
    if unlisted:
        line = (
            f"  … and {len(unlisted)} more deletable orphan(s) not shown: "
            f"{sum(len(r.removed) for _, r in unlisted)} path(s) to delete"
        )
        kept = sum(len(r.refused) for _, r in unlisted)
        if kept:
            line += f", {kept} refused"
        runs.append((f"{line}\n", "dim"))
    # A deletable orphan can still have paths the delete refuses.
    stays = [item for _, result in listed for item in result.refused.items()]
    if stays:
        heading = (
            f"\n{len(stays)} path(s) of the orphans listed will be REFUSED and left on disk:\n"
        )
        runs.append((heading, "red"))
        for path, reason in stays:
            runs.append((f"  ✗ {safe(path)} — {safe(reason)}\n", "red"))
    if refused:
        runs.append((f"\n{len(refused)} orphan(s) will be REFUSED and left on disk:\n", "red"))
        for orphan, result in refused[:5]:
            reason = next(iter(result.refused.values()), "refused")
            runs.append((f"  ✗ {safe(orphan.reason)} — {safe(reason)}\n", "red"))
        if len(refused) > 5:
            runs.append((f"  … and {len(refused) - 5} more refused orphan(s) not shown\n", "red"))
    return runs


def orphan_phrase(previews: list[tuple[Orphan, DeleteResult]]) -> str | None:
    """Return the phrase a confirmation to delete these orphans must have typed.

    Derived from the exact list the caller will delete, so what the user sees
    always matches what they must type. Several orphans always need it. One
    orphan can group many paths (stale artifacts are reported a class at a
    time), and removing many paths is a bulk delete: it needs the phrase too,
    never a plain yes.

    Args:
        previews: Each orphan with its dry run, as the confirmation shows them.

    Returns:
        ``"DELETE <n>"``, or ``None`` when a plain yes will do.
    """
    if len(previews) == 1:
        removes = len(previews[0][1].removed)
        return f"DELETE {removes}" if removes > 1 else None
    return f"DELETE {len(previews)}"


def partial_delete_notice(
    session: Session, outcome: DeleteResult, escape: Callable[[object], str] = safe
) -> str:
    """Say what a delete that refused something left on disk.

    The delete did something — removed a path, or did the work its ``note``
    describes — so it is not :attr:`~sx.model.DeleteResult.failed`, but it is
    no success either: Oh My Pi's delete, for one, stops at a backup it cannot
    remove and keeps the transcript. The first refusal is the one that stopped
    the rest.

    Args:
        session: The session deleted.
        outcome: What the delete did; ``refused`` is not empty.
        escape: Makes text read off disk safe to show where the notice goes.

    Returns:
        The notice.
    """
    stayed = list(outcome.refused)
    names = ", ".join(escape(path.name or path) for path in stayed[:PATHS_NAMED])
    if len(stayed) > PATHS_NAMED:
        names += f" and {len(stayed) - PATHS_NAMED} more"
    reason = escape(next(iter(outcome.refused.values())))
    done: list[str] = []
    if outcome.removed:
        done.append(f"{len(outcome.removed)} path(s) · {human_size(outcome.freed_bytes)}")
    if outcome.note:
        done.append(escape(outcome.note))
    if session.primary_path in outcome.refused:
        return (
            f"Session NOT deleted — {len(stayed)} path(s) stayed on disk, its transcript "
            f"among them: {names} ({reason}). Removed only {' · '.join(done)}."
        )
    return (
        f"Partly deleted — {len(stayed)} path(s) stayed on disk: {names} ({reason}). "
        f"Removed {' · '.join(done)}."
    )


def cleanup_summary(results: dict[str, DeleteResult]) -> str:
    """Say what removing a project's state did.

    Args:
        results: Per harness, what the cleanup did.

    Returns:
        One line; its notes are read off disk, so escape it for where it goes.
    """
    freed = sum(r.freed_bytes for r in results.values())
    refused = sum(len(r.refused) for r in results.values())
    notes = [r.note for r in results.values() if r.note]
    detail = f"project state removed · {human_size(freed)}"
    if notes:
        detail += " · " + " · ".join(notes)
    if refused:
        detail += f" · {refused} refused"
    return detail
