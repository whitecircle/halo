"""A 4xx from the engine's session close means the update did not land server-side: the client must fail loud and
mark the engine unusable (leaving it paused), never wait out the group teardown with rollouts queuing behind a pause."""

import pytest
import requests

from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from tests.common.weight_sync import offline_client


def _http_400():
    resp = requests.Response()
    resp.status_code = 400
    resp._content = b'{"success": false, "message": "update did not land"}'
    resp.url = "http://localhost:30000" + SGLangWeightSyncClient.SESSION_CLOSE_ENDPOINT
    return requests.exceptions.HTTPError("400 Client Error", response=resp)


def test_session_close_400_fails_loud_and_marks_engine_unusable(monkeypatch):
    client = offline_client(SGLangWeightSyncClient, "http://localhost:30000")
    client._update_session_open = True
    client._update_session_confirmed = True

    def refuse_close(method, path, **kwargs):
        if path == SGLangWeightSyncClient.SESSION_CLOSE_ENDPOINT:
            raise _http_400()
        raise AssertionError(f"unexpected call {method} {path}")

    monkeypatch.setattr(client, "request", refuse_close)

    with pytest.raises(RuntimeError, match="refused to close the weight-update session"):
        client._end_update_session()

    assert client._update_session_open is False
    assert client._unusable_reason is not None
