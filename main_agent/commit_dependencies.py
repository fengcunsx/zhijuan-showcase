"""Read-only chapter admission probes, independent of durable execution policy."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Callable, Protocol


class CommitDependency(StrEnum):
    GRAPH = "graph"
    EMBEDDING = "embedding"


@dataclass(frozen=True)
class DependencyReport:
    """A safe admission result, with no endpoint, credential or provider error text."""

    unavailable: tuple[CommitDependency, ...] = ()

    @property
    def message(self) -> str:
        """Render trusted service names; no I/O, writes or transaction ownership."""
        names = {CommitDependency.GRAPH: "图数据库", CommitDependency.EMBEDDING: "嵌入服务"}
        return ("依赖不可用：" + "、".join(names[item] for item in self.unavailable)
                + "未启动、无法连接或健康检查未通过。入库未开始，不扣三次入库预算。"
                  "请检查对应服务；恢复后由用户说“重新入库”，再用 chapter.commit.request 重试原批准稿；不会自动重试。")


class CommitDependencyProbe(Protocol):
    """Read bounded external health without any schema or novel mutation."""

    def check(self) -> DependencyReport:
        """Check all configured dependencies once.

        Args:
            None.

        Returns:
            Trusted unavailable service identifiers; empty means admission may proceed.

        Raises:
            Exception: Invalid probe configuration, not a service failure.

        Transactions:
            No storage transaction may be held by the caller during network I/O.
        """
        ...


class ReadOnlyCommitProbe:
    """Compose independent bounded health calls; never echo their exceptions.

    Args:
        graph: Read-only graph query, with connection/acquisition/query timeouts.
        embedding: Read-only health request with a short socket timeout.

    Returns:
        A probe that checks both configured services once per admission request.

    Raises:
        None at construction; service failures become DependencyReport values.

    Transactions:
        Calls own their external read resources. No application write occurs.
    """

    def __init__(self, graph: Callable[[], None], embedding: Callable[[], None]):
        self.calls = ((CommitDependency.GRAPH, graph), (CommitDependency.EMBEDDING, embedding))

    def check(self) -> DependencyReport:
        """Check both services and normalize failures without automatic retries.

        Args:
            None.

        Returns:
            One report containing all unavailable dependencies.

        Raises:
            None. Service exceptions are classified without exposing raw text.

        Transactions:
            External read calls only; caller owns subsequent admission writes.
        """
        unavailable = []
        for service, call in self.calls:
            try:
                call()
            except Exception:
                unavailable.append(service)
        return DependencyReport(tuple(unavailable))
