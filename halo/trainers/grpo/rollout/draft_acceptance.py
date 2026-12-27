"""How often the rollout servers accept their own drafts, per round, under speculative decoding."""

import logging
from collections.abc import Mapping, Sequence

from halo.weight_sync.clients.base import DraftCounts, WeightSyncClientBase
from halo.weight_sync.clients.server_calls import map_concurrently

logger = logging.getLogger(__name__)

SPEC_ACCEPTANCE_KEY = "rollout/spec_acceptance"
SPEC_DRAFT_TOKENS_KEY = "rollout/spec_draft_tokens"


class DraftAcceptance:
    """What the servers drafted and accepted between two reads of their counters, the first at construction. Built on
    the main process alone, since a server's counters hold every rank's requests. A read is plain HTTP to the server's
    url, so ``clients`` need no weight-sync group and outlive a server's restart."""

    def __init__(self, clients: Sequence[WeightSyncClientBase]):
        self._clients = clients
        # By server url; ``None`` for a server that does not draft, which is not asked again.
        self._last: dict[str, DraftCounts | None] = {}
        self._drafted_since_last_read()

    def log_round(self, metrics: Mapping[str, list[float]]) -> None:
        """Append the round to ``metrics``, or nothing where no server drafted."""
        accepted, drafted = self._drafted_since_last_read()
        if drafted:
            metrics[SPEC_ACCEPTANCE_KEY].append(accepted / drafted)
            metrics[SPEC_DRAFT_TOKENS_KEY].append(drafted)

    def _drafted_since_last_read(self) -> DraftCounts:
        """Over every server that answers. One that fails to keeps its last reading, so the next covers both rounds.
        With none yet, the next only sets it."""
        clients = [client for client in self._clients if self._last.get(client.base_url, True) is not None]
        accepted = drafted = 0.0
        for client, answer in zip(clients, map_concurrently(self._read, clients), strict=True):
            if isinstance(answer, Exception):
                logger.warning(f"Could not read the draft counters of {client.base_url}: {answer}")
                continue
            last = self._last.get(client.base_url)
            self._last[client.base_url] = answer
            if answer is None or last is None:
                continue
            if not 0 <= answer.accepted - last.accepted <= answer.drafted - last.drafted:
                # No running server moves its counters so: it restarted, and they began again at zero.
                last = DraftCounts(accepted=0.0, drafted=0.0)
            accepted += answer.accepted - last.accepted
            drafted += answer.drafted - last.drafted
        return DraftCounts(accepted, drafted)

    @staticmethod
    def _read(client: WeightSyncClientBase) -> DraftCounts | None | Exception:
        try:
            return client.read_draft_counts()
        except Exception as e:  # a metric's read must not end the run
            return e
