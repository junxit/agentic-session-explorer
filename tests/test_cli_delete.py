"""``sx show``, ``export``, ``delete`` and ``orphans``: what the TUI does, from the command line.

These commands are all an install without the ``tui`` extra has for reading and
deleting sessions, so they must confirm, check and refuse as the TUI does. The
plan, the preview and the checks made after the confirmation are the same
:class:`~sx.service.DeleteService` steps; these tests hold the command line to
them: the typed phrase for a live session, the session checked again after the
prompt (gone, or turned live), an export that fails stopping the delete, and the
project's state removed only with its last session.

``sx.cli.build_registry`` serves a fake harness whose store, like every file
here, lives under ``tmp_path``, as do the op-log and the working directory.
Nothing here imports the TUI: these tests run where Textual is not installed.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from sx.adapters.base import HarnessAdapter
from sx.cli import LIVE_DELETE_WARNING, main
from sx.memory import MemoryFile
from sx.model import (
    Capability,
    DeleteResult,
    Message,
    Orphan,
    OrphanKind,
    ProjectLeftovers,
    Role,
    Session,
)
from sx.util import dir_size

PROJECT = "/proj"
#: An OSC title change, terminated by BEL.
OSC = "\x1b]0;PWNED\x07"
#: Long ago, so nothing written here counts as live unless a test says so.
OLD = 1_700_000_000


class _Store(HarnessAdapter):
    """A harness keeping each project's transcripts in one folder, as Pi does.

    Attributes:
        folder: The project's folder, which ``project_leftovers`` offers.
        titles: Each session's title, by id.
        cleaned: Every ``delete_project_leftovers`` call that was not a dry run.
        orphans: What ``find_orphans`` reports.
    """

    name = "fake"
    display = "Fake"
    capabilities = Capability.BROWSE | Capability.DELETE | Capability.ORPHANS

    def __init__(self, root: Path) -> None:
        """Create the store and its project folder."""
        self._root = root
        self.folder = root / "proj-folder"
        self.folder.mkdir(parents=True)
        self.titles: dict[str, str] = {}
        self.cleaned: list[ProjectLeftovers] = []
        self.orphans: list[Orphan] = []

    def add(self, session_id: str, *, title: str = "a title", live: bool = False) -> Path:
        """Write a transcript for ``session_id``, as the harness would.

        Args:
            session_id: The session's id, also its file's name.
            title: Its title.
            live: Leave it freshly written instead of back-dating it.

        Returns:
            The transcript's path.
        """
        path = self.folder / f"{session_id}.jsonl"
        path.write_text("{}\n", encoding="utf-8")
        if not live:
            os.utime(path, (OLD, OLD))
        self.titles[session_id] = title
        return path

    def orphan(self, name: str, *, files: int = 1, root: Path | None = None) -> Orphan:
        """Make a back-dated folder of ``files`` transcripts, and report it as an orphan.

        Args:
            name: The folder's name.
            files: How many files it holds.
            root: Where it is made; the store by default.

        Returns:
            The orphan.
        """
        folder = (root or self._root) / name
        folder.mkdir(parents=True)
        for index in range(files):
            path = folder / f"{index}.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            os.utime(path, (OLD, OLD))
        os.utime(folder, (OLD, OLD))
        orphan = Orphan(
            harness=self.name,
            kind=OrphanKind.DEAD_PROJECT,
            paths=[folder],
            reason=f"/gone/{name} no longer exists",
            size_bytes=dir_size(folder),
        )
        self.orphans.append(orphan)
        return orphan

    def store_roots(self) -> list[Path]:
        """The synthetic store."""
        return [self._root]

    def discover(self):
        """Yield one session per transcript in the project folder."""
        for path in sorted(self.folder.glob("*.jsonl")):
            yield Session(
                harness=self.name,
                session_id=path.stem,
                project_path=PROJECT,
                title=self.titles.get(path.stem, path.stem),
                modified=datetime(2026, 5, 30, 12, 0),
                paths=[path],
            )

    def load(self, session: Session) -> list[Message]:
        """Return a two-message transcript naming the session."""
        return [
            Message(Role.USER, text=f"question in {session.session_id}"),
            Message(Role.ASSISTANT, text="the answer"),
        ]

    def project_leftovers(self, project: str) -> ProjectLeftovers | None:
        """Offer the project folder."""
        if not self.folder.is_dir():
            return None
        return ProjectLeftovers(
            project_path=project, paths=[self.folder], size_bytes=dir_size(self.folder)
        )

    def delete_project_leftovers(
        self, leftovers: ProjectLeftovers, *, dry_run: bool = False
    ) -> DeleteResult:
        """Record the call, then remove the folder through the store guard."""
        if not dry_run:
            self.cleaned.append(leftovers)
        return self._delete_paths(leftovers.paths, dry_run=dry_run)

    def find_orphans(self) -> list[Orphan]:
        """Report the orphans made with :meth:`orphan`."""
        return list(self.orphans)


class _StuckSidecar(_Store):
    """Removes a session's transcript but refuses a sidecar next to it."""

    def delete(self, session: Session, *, dry_run: bool = False) -> DeleteResult:
        """Remove the transcript; refuse the sidecar."""
        result = self._delete_paths(list(session.paths), dry_run=dry_run)
        result.skipped[self.folder / "x.meta"] = "outside store root (refused)"
        return result


@pytest.fixture
def serve(monkeypatch, tmp_path):
    """Return a function that makes the registry serve one adapter, made under ``tmp_path``.

    The op-log and the working directory move to ``tmp_path`` as well.
    """
    monkeypatch.setenv("SX_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("SX_LOG_FILE", str(tmp_path / "ops.log"))
    monkeypatch.chdir(tmp_path)

    def install(adapter_type: type[_Store] = _Store) -> _Store:
        """Serve a new ``adapter_type`` as the whole registry.

        Returns:
            The adapter.
        """
        adapter = adapter_type(tmp_path / "store")
        monkeypatch.setattr("sx.cli.build_registry", lambda: ([adapter], []))
        return adapter

    return install


class _Tty:
    """Stands in for stdin: a terminal, or not."""

    def __init__(self, tty: bool) -> None:
        """Say whether this is a terminal."""
        self._tty = tty

    def isatty(self) -> bool:
        """Report whether this is a terminal."""
        return self._tty


def _terminal(monkeypatch, *answers: str, on_prompt=None) -> list[str]:
    """Make stdin a terminal that gives ``answers`` in turn.

    Args:
        monkeypatch: The test's monkeypatch.
        *answers: What the user types at each prompt.
        on_prompt: Called at each prompt before it is answered — what happens
            on disk while the user decides.

    Returns:
        The prompts asked, filled in as they are.
    """
    prompts: list[str] = []
    replies = iter(answers)

    def ask(prompt: str) -> str:
        """Record the prompt, let the world move on, and answer it."""
        prompts.append(prompt)
        if on_prompt is not None:
            on_prompt()
        return next(replies)

    monkeypatch.setattr("sx.cli.sys.stdin", _Tty(True))
    monkeypatch.setattr("builtins.input", ask)
    return prompts


def _log(tmp_path: Path) -> list[dict]:
    """Return the op-log's records."""
    path = tmp_path / "ops.log"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --- finding the session -------------------------------------------------------


def test_show_prints_the_transcript_found_by_the_start_of_its_id(serve, capsys):
    """``sx list`` shows 8 characters of an id; those are enough."""
    serve().add("1f0a8c2e-aaaa", title="Fix the build")

    assert main(["show", "1f0a8c2e"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Fix the build\n")
    assert "question in 1f0a8c2e-aaaa" in out and "the answer" in out
    assert "Exported" not in out, "nothing was exported"


def test_a_short_or_unknown_id_matches_nothing(serve, capsys):
    """A prefix under four characters matches too easily to act on."""
    serve().add("1f0a8c2e-aaaa")

    assert main(["show", "1f0"]) == 1
    assert "give at least 4 characters of its id" in capsys.readouterr().err
    assert main(["show", "ffff0000"]) == 1
    assert "No session matches ffff0000" in capsys.readouterr().err


def test_an_ambiguous_id_lists_the_candidates_and_deletes_nothing(serve, tmp_path, capsys):
    """Two sessions starting the same way: neither goes, both are named."""
    store = serve()
    first, second = store.add("1f0a8c2e-aaaa"), store.add("1f0a8c2e-bbbb")

    assert main(["delete", "1f0a8c2e", "--yes"]) == 2
    err = capsys.readouterr().err
    assert "2 sessions match 1f0a8c2e" in err
    assert "1f0a8c2e-aaaa" in err and "1f0a8c2e-bbbb" in err
    assert first.exists() and second.exists()
    assert _log(tmp_path) == []


def test_an_exact_id_wins_over_the_longer_ids_it_starts(serve):
    """The whole id names one session, even when it is the start of another."""
    store = serve()
    exact, longer = store.add("1f0a8c2e"), store.add("1f0a8c2e-bbbb")

    assert main(["delete", "1f0a8c2e", "--yes"]) == 0
    assert not exact.exists() and longer.exists()


def test_an_unknown_harness_is_named(serve, capsys):
    """A typo in --harness says so, rather than finding no session."""
    serve().add("1f0a8c2e-aaaa")

    assert main(["show", "1f0a8c2e", "--harness", "nope"]) == 2
    assert "No harness named nope" in capsys.readouterr().err


# --- show and export ------------------------------------------------------------


def test_show_neutralizes_escapes_read_from_the_session(serve, capsys):
    """A title read off disk cannot drive the terminal it is printed to."""
    serve().add("1f0a8c2e-aaaa", title=f"{OSC}title")

    assert main(["show", "1f0a8c2e"]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out
    assert "␛]0;PWNED␇title" in out


def test_export_writes_markdown_and_never_overwrites(serve, tmp_path, capsys):
    """A second export of the same session gets a new name."""
    serve().add("1f0a8c2e-aaaa", title="Fix the build")
    out_dir = tmp_path / "out"

    assert main(["export", "1f0a8c2e", "--dir", str(out_dir)]) == 0
    assert main(["export", "1f0a8c2e", "--dir", str(out_dir)]) == 0
    first, second = sorted(out_dir.glob("*.md"))
    assert first.read_text(encoding="utf-8").startswith("# Fix the build\n")
    assert "- **Exported:**" in second.read_text(encoding="utf-8")
    assert f"Exported → {second}" in capsys.readouterr().out


# --- delete -----------------------------------------------------------------------


def test_delete_previews_deletes_and_logs(serve, tmp_path, capsys):
    """The preview names what goes; the delete is logged like the TUI's."""
    store = serve()
    path = store.add("1f0a8c2e-aaaa")
    other = store.add("77aa0000-cccc")

    assert main(["delete", "1f0a8c2e", "--yes"]) == 0
    out = capsys.readouterr().out
    assert f"  • {path}\n" in out and "Total: 1 path(s)" in out
    assert "kept — 1 other session(s) still use this project" in out
    assert "Deleted: 1 path(s)" in out
    assert not path.exists() and other.exists()
    [entry] = _log(tmp_path)
    assert entry["action"] == "delete_session" and entry["id"] == "1f0a8c2e-aaaa"


def test_a_dry_run_deletes_nothing(serve, tmp_path, capsys):
    """``--dry-run`` shows the preview and stops."""
    path = serve().add("1f0a8c2e-aaaa")

    assert main(["delete", "1f0a8c2e", "--dry-run"]) == 0
    assert "Dry run — nothing was changed." in capsys.readouterr().out
    assert path.exists() and _log(tmp_path) == []


def test_without_a_terminal_delete_needs_yes(serve, capsys, monkeypatch):
    """Nobody can confirm, so nothing is deleted."""
    path = serve().add("1f0a8c2e-aaaa")
    monkeypatch.setattr("sx.cli.sys.stdin", _Tty(False))

    assert main(["delete", "1f0a8c2e"]) == 1
    assert "Re-run with --yes" in capsys.readouterr().err
    assert path.exists()


def test_an_idle_session_takes_a_plain_yes(serve, monkeypatch):
    """Without the phrase there is no undo, so the prompt asks before anything goes."""
    path = serve().add("1f0a8c2e-aaaa")
    prompts = _terminal(monkeypatch, "y")

    assert main(["delete", "1f0a8c2e"]) == 0
    assert prompts == ["\nProceed? [y/N] "]
    assert not path.exists()


def test_a_live_session_needs_the_typed_phrase(serve, capsys, monkeypatch):
    """A plain yes is not enough for a session in use; ``DELETE`` is."""
    path = serve().add("1f0a8c2e-aaaa", live=True)
    prompts = _terminal(monkeypatch, "y")

    assert main(["delete", "1f0a8c2e"]) == 1
    assert prompts == ['\nType "DELETE" to proceed: ']
    assert LIVE_DELETE_WARNING in capsys.readouterr().out
    assert path.exists()

    _terminal(monkeypatch, "DELETE")
    assert main(["delete", "1f0a8c2e"]) == 0
    assert not path.exists()


def test_a_session_that_turns_live_at_the_prompt_is_not_deleted(serve, capsys, monkeypatch):
    """A plain yes never covered a live session (the TUI's D10)."""
    path = serve().add("1f0a8c2e-aaaa")
    _terminal(monkeypatch, "y", on_prompt=lambda: os.utime(path, None))

    assert main(["delete", "1f0a8c2e"]) == 1
    assert "became active while waiting for confirmation" in capsys.readouterr().err
    assert path.exists()


def test_a_session_deleted_at_the_prompt_is_reported_gone(serve, tmp_path, capsys, monkeypatch):
    """Gone, not active; and no archive of a session that is not there."""
    path = serve().add("1f0a8c2e-aaaa")
    _terminal(monkeypatch, "y", on_prompt=path.unlink)

    assert main(["delete", "1f0a8c2e", "--export-first"]) == 1
    err = capsys.readouterr().err
    assert f"Nothing was deleted — the session no longer exists: {path} is gone." in err
    assert not (tmp_path / "session-exports").exists()
    assert _log(tmp_path) == []


def test_export_first_archives_before_deleting(serve, tmp_path):
    """The archive holds the transcript, and only then does the session go."""
    path = serve().add("1f0a8c2e-aaaa")
    archive_dir = tmp_path / "archive"

    assert main(["delete", "1f0a8c2e", "--yes", "--export-first", "--dir", str(archive_dir)]) == 0
    [archive] = archive_dir.glob("*.md")
    assert "question in 1f0a8c2e-aaaa" in archive.read_text(encoding="utf-8")
    assert not path.exists()


def test_a_failed_export_deletes_nothing(serve, tmp_path, capsys):
    """No archive, no delete."""
    path = serve().add("1f0a8c2e-aaaa")
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x", encoding="utf-8")

    assert main(["delete", "1f0a8c2e", "--yes", "--export-first", "--dir", str(blocker)]) == 1
    assert "Export failed, so nothing was deleted" in capsys.readouterr().err
    assert path.exists() and _log(tmp_path) == []


def test_a_partly_refused_delete_names_what_stayed_and_exits_nonzero(serve, capsys):
    """Something removed is not success when something else stayed."""
    store = serve(_StuckSidecar)
    path = store.add("1f0a8c2e-aaaa")

    assert main(["delete", "1f0a8c2e", "--yes"]) == 1
    err = capsys.readouterr().err
    assert "Partly deleted — 1 path(s) stayed on disk: x.meta (outside store root (refused))" in err
    assert f"  ✗ {store.folder / 'x.meta'} — outside store root (refused)" in err
    assert not path.exists()


def test_the_preview_and_outcome_neutralize_escapes(serve, capsys):
    """Nothing read off disk reaches the terminal as a control sequence."""
    serve().add("1f0a8c2e-aaaa", title=f"{OSC}title")

    assert main(["delete", "1f0a8c2e", "--yes"]) == 0
    captured = capsys.readouterr()
    assert "\x1b" not in captured.out + captured.err
    assert "␛]0;PWNED␇title" in captured.out


# --- the project's state ------------------------------------------------------------


def test_project_state_goes_with_the_last_session(serve, capsys):
    """Asked for, and the project's last session: its folder goes too."""
    store = serve()
    path = store.add("1f0a8c2e-aaaa")

    assert main(["delete", "1f0a8c2e", "--yes", "--project-state"]) == 0
    out = capsys.readouterr().out
    assert "this is the LAST session for this project; --project-state removes" in out
    assert "project state removed" in out
    assert not path.exists()
    assert len(store.cleaned) == 1 and not store.folder.exists()


def test_without_the_flag_the_last_sessions_state_is_kept(serve, capsys):
    """The preview says how to ask; nothing project-scoped goes unasked."""
    store = serve()
    store.add("1f0a8c2e-aaaa")

    assert main(["delete", "1f0a8c2e", "--yes"]) == 0
    assert "add --project-state to remove the above as well" in capsys.readouterr().out
    assert store.cleaned == [] and store.folder.is_dir()


def test_project_state_stays_while_another_session_uses_the_project(serve, capsys):
    """Asked for, but not the last session: kept, said so, and the exit says so too."""
    store = serve()
    store.add("1f0a8c2e-aaaa")
    other = store.add("77aa0000-cccc")

    assert main(["delete", "1f0a8c2e", "--yes", "--project-state"]) == 1
    out = capsys.readouterr().out
    assert "--project-state: project state kept — 1 other session(s) still use this project." in out
    assert store.cleaned == [] and other.exists()


def test_project_state_stays_when_a_session_appears_at_the_prompt(serve, capsys, monkeypatch):
    """The stores are counted again after the prompt, as the TUI does."""
    store = serve()
    path = store.add("1f0a8c2e-aaaa")
    _terminal(monkeypatch, "y", on_prompt=lambda: store.add("77aa0000-cccc"))

    assert main(["delete", "1f0a8c2e", "--project-state"]) == 1
    assert "Project state kept — 1 other session(s) now use this project." in (
        capsys.readouterr().err
    )
    assert not path.exists()
    assert store.cleaned == [] and (store.folder / "77aa0000-cccc.jsonl").exists()


# --- orphans --------------------------------------------------------------------------


def test_orphans_lists_without_deleting(serve, capsys):
    """Listing is read-only."""
    store = serve()
    first, second = store.orphan("one"), store.orphan("two")

    assert main(["orphans"]) == 0
    out = capsys.readouterr().out
    assert "/gone/one no longer exists" in out and "/gone/two no longer exists" in out
    assert "2 orphan(s)" in out
    assert first.paths[0].is_dir() and second.paths[0].is_dir()


def test_deleting_every_orphan_needs_the_counted_phrase(serve, tmp_path, monkeypatch):
    """``DELETE 2`` for two orphans; anything else deletes nothing."""
    store = serve()
    first, second = store.orphan("one"), store.orphan("two")
    prompts = _terminal(monkeypatch, "DELETE")

    assert main(["orphans", "--delete"]) == 1
    assert prompts == ['\nType "DELETE 2" to proceed: ']
    assert first.paths[0].is_dir() and second.paths[0].is_dir()

    _terminal(monkeypatch, "DELETE 2")
    assert main(["orphans", "--delete"]) == 0
    assert not first.paths[0].exists() and not second.paths[0].exists()
    assert [entry["action"] for entry in _log(tmp_path)] == ["delete_orphan", "delete_orphan"]


def test_one_orphan_of_one_path_takes_a_plain_yes(serve, monkeypatch):
    """One path is no bulk delete."""
    orphan = serve().orphan("one")
    prompts = _terminal(monkeypatch, "y")

    assert main(["orphans", "--delete"]) == 0
    assert prompts == ["\nProceed? [y/N] "]
    assert not orphan.paths[0].exists()


def test_orphans_delete_without_a_terminal_needs_yes(serve, capsys, monkeypatch):
    """Nobody can confirm, so nothing is deleted."""
    orphan = serve().orphan("one")
    monkeypatch.setattr("sx.cli.sys.stdin", _Tty(False))

    assert main(["orphans", "--delete"]) == 1
    assert "Re-run with --yes" in capsys.readouterr().err
    assert orphan.paths[0].is_dir()


def test_an_orphans_dry_run_deletes_nothing(serve, tmp_path, capsys):
    """The preview, and nothing else."""
    store = serve()
    orphan = store.orphan("one", files=2)

    assert main(["orphans", "--delete", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"  • {orphan.paths[0]}\n" in out and "contains 2 file(s), 2 transcript(s)" in out
    assert orphan.paths[0].is_dir() and _log(tmp_path) == []


def test_a_refused_orphan_stays_and_exits_nonzero(serve, tmp_path, capsys):
    """An orphan outside the store is refused, named, and kept."""
    store = serve()
    outside = store.orphan("escaped", root=tmp_path / "elsewhere")

    assert main(["orphans", "--delete", "--yes"]) == 1
    err = capsys.readouterr().err
    assert "Nothing was deleted · 1 refused" in err
    assert f"  ✗ {outside.paths[0]} — " in err
    assert outside.paths[0].is_dir()


def test_orphans_can_be_narrowed_to_one_harness(serve, capsys):
    """``--harness`` keeps every other harness's orphans out of the list."""
    serve().orphan("one")

    assert main(["orphans", "--harness", "other"]) == 0
    assert "No orphans found." in capsys.readouterr().out


# --- memory -------------------------------------------------------------------------


def test_deleting_memory_asks_for_delete_not_move(serve, tmp_path, monkeypatch, capsys):
    """The memory delete's confirmation once asked the user to type MOVE."""
    document = tmp_path / "a-fact.md"
    document.write_text("remember\n", encoding="utf-8")
    memory = MemoryFile(path=document, project_path=PROJECT, name="a-fact", kind="project")
    monkeypatch.setattr("sx.cli.discover_memories", lambda: [memory])
    prompts = _terminal(monkeypatch, "MOVE")

    assert main(["memory", "--delete"]) == 1
    assert prompts == ['\nType "DELETE" to proceed: ']
    assert "Canceled — nothing was changed." in capsys.readouterr().out
    assert document.exists()
