"""Bind novel authorization/index and read ports at the application composition root."""
from durable_control.caller import RunReader
from main_agent.chapter_sequence_composition import chapter_sequence
from main_agent.durable_v2.novel_commit import NovelCommitAdapter, NovelRunPort
from main_agent.novel_commit import NovelCommitAuthorization, NovelCommitQuery, NovelCommitCoordinator
from main_agent.novel_commit_application import NovelCommitApplication
from main_agent.novel_commit_records import LocalCommitRecords
from orchestration.journal import ChapterJournalStore


def compose_novel_commits(root, store, config, providers):
    """Construct lazy ports; no Run starts and no graph connection opens here."""
    records = LocalCommitRecords(root)
    runs = NovelRunPort(RunReader(store.database))
    query = NovelCommitQuery(records, runs, ChapterJournalStore(root))
    novel_id = providers.manifest.config.get('novel') if providers.manifest else None
    if providers.chapter_execution is None or not novel_id:
        return None, query, None
    numbering = chapter_sequence(root, novel_id)
    sanitize = providers.draft_sanitize or (lambda value: value)
    authorization = NovelCommitAuthorization(store, records, numbering)
    coordinator = NovelCommitCoordinator(authorization, query, sanitize, providers.commit_dependency_probe)
    application = NovelCommitApplication(root, store, coordinator, novel_id)
    adapter = NovelCommitAdapter(authorization, query, providers.chapter_execution, sanitize, config.chapter_commit_timeout_seconds)
    return application, query, adapter
