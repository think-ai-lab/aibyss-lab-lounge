"""
test_obs.py — obs.py (OBS WebSocket クライアント) のテスト

obsws-python をモックして実接続なしで検証する。
conftest.py の reset_obs_module_state fixture でテスト間の状態分離を担保。

【Group 構成前提】
OBS WebSocket API v5 では Group は内部的に Scene として扱われるため、
API 呼び出し時の scene_name にはキャラクター slug（グループ名）を渡す。
"""

import re
import sys
from unittest.mock import MagicMock, patch

import pytest

import lab_lounge.obs as obs_mod


class OBSSDKRequestError(Exception):
    """obsws-python が、OBS に断られたときに出す例外の代わり。obs.py は名前で見分ける。

    ほかの例外は「OBS が答えていない」扱いになり、つなぎ直しに回る (test_obs_link.py で、本物の部品を通して確かめる)。
    """


@pytest.fixture(autouse=True)
def wait_until_applied(monkeypatch):
    """立ち絵を送るのは裏のスレッドなので、待つ上限を長くして、set_pose の直後に結果を確かめられるようにする。"""
    monkeypatch.setattr(obs_mod, "_APPLY_WAIT_SEC", 10.0)


# ─── init_obs ────────────────────────────────────────────────────


class TestInitObs:
    def test_no_url_is_noop(self, monkeypatch):
        """L2_OBS_WS_URL 未設定なら no-op (接続せずに終了)。"""
        monkeypatch.delenv("L2_OBS_WS_URL", raising=False)
        obs_mod.init_obs()
        assert obs_mod._client is None
        assert obs_mod._connected is False

    def test_connection_success(self, monkeypatch):
        """接続成功時は _client がセットされる。"""
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://localhost:4455")
        monkeypatch.setenv("L2_OBS_WS_PASSWORD", "secret")

        mock_client_instance = MagicMock()
        mock_obsws = MagicMock()
        mock_obsws.ReqClient.return_value = mock_client_instance

        with patch.dict(sys.modules, {"obsws_python": mock_obsws}):
            obs_mod.init_obs()

        assert obs_mod._client is mock_client_instance
        assert obs_mod._connected is True
        # ReqClient が正しい引数で呼ばれたことを確認
        mock_obsws.ReqClient.assert_called_once()
        call_kwargs = mock_obsws.ReqClient.call_args.kwargs
        assert call_kwargs["host"] == "localhost"
        assert call_kwargs["port"] == 4455
        assert call_kwargs["password"] == "secret"

    def test_connection_success_log_does_not_leak_host_port_password(
        self, monkeypatch, caplog,
    ):
        """接続成功ログに host / port / password が含まれない (配信中の漏洩防止)。"""
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://192.0.2.101:4455")
        monkeypatch.setenv("L2_OBS_WS_PASSWORD", "secretpass123")

        mock_obsws = MagicMock()
        mock_obsws.ReqClient.return_value = MagicMock()

        with patch.dict(sys.modules, {"obsws_python": mock_obsws}):
            with caplog.at_level("INFO", logger="lab_lounge.obs"):
                obs_mod.init_obs()

        all_messages = " ".join(r.getMessage() for r in caplog.records)
        # 機密情報がログに出ない
        assert "192.0.2.101" not in all_messages
        assert "4455" not in all_messages
        assert "secretpass123" not in all_messages
        # 環境変数名のみが含まれる
        assert "L2_OBS_WS_URL" in all_messages

    def test_connection_failure_log_does_not_leak_details(
        self, monkeypatch, caplog,
    ):
        """接続失敗ログに host / port / password / 例外詳細が含まれない。"""
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://192.0.2.101:4455")
        monkeypatch.setenv("L2_OBS_WS_PASSWORD", "secretpass123")

        mock_obsws = MagicMock()
        # 例外メッセージに host/port が含まれる典型ケース
        mock_obsws.ReqClient.side_effect = ConnectionRefusedError(
            "Connection refused: 192.0.2.101:4455 (auth=secretpass123)"
        )

        with patch.dict(sys.modules, {"obsws_python": mock_obsws}):
            with caplog.at_level("WARNING", logger="lab_lounge.obs"):
                obs_mod.init_obs()

        all_messages = " ".join(r.getMessage() for r in caplog.records)
        assert "192.0.2.101" not in all_messages
        assert "secretpass123" not in all_messages
        # 例外クラス名のみが残る
        assert "ConnectionRefusedError" in all_messages

    def test_connection_failure_graceful(self, monkeypatch):
        """接続失敗時は _client=None のまま、例外を投げない。"""
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://localhost:4455")

        mock_obsws = MagicMock()
        mock_obsws.ReqClient.side_effect = RuntimeError("connection refused")

        with patch.dict(sys.modules, {"obsws_python": mock_obsws}):
            obs_mod.init_obs()  # should not raise

        assert obs_mod._client is None
        assert obs_mod._connected is False

    def test_obsws_python_not_installed(self, monkeypatch):
        """obsws-python 未インストール時は no-op。"""
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://localhost:4455")

        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "obsws_python":
                raise ImportError("mocked missing")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=mock_import):
            obs_mod.init_obs()

        assert obs_mod._client is None

    def test_init_only_runs_once(self, monkeypatch):
        """init_obs を複数回呼んでも接続試行は 1 回のみ。"""
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://localhost:4455")

        mock_obsws = MagicMock()
        mock_obsws.ReqClient.return_value = MagicMock()

        with patch.dict(sys.modules, {"obsws_python": mock_obsws}):
            obs_mod.init_obs()
            obs_mod.init_obs()  # 2 回目
            obs_mod.init_obs()  # 3 回目

        # ReqClient は 1 回しか呼ばれない
        assert mock_obsws.ReqClient.call_count == 1

    def test_parse_ws_url_with_scheme(self, monkeypatch):
        """ws://host:port 形式を正しくパース。"""
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://192.168.1.100:4455")

        mock_obsws = MagicMock()
        mock_obsws.ReqClient.return_value = MagicMock()

        with patch.dict(sys.modules, {"obsws_python": mock_obsws}):
            obs_mod.init_obs()

        call_kwargs = mock_obsws.ReqClient.call_args.kwargs
        assert call_kwargs["host"] == "192.168.1.100"
        assert call_kwargs["port"] == 4455

    def test_parse_ws_url_without_scheme(self, monkeypatch):
        """host:port 形式（スキーマなし）も受け付ける。"""
        monkeypatch.setenv("L2_OBS_WS_URL", "192.168.1.100:4455")

        mock_obsws = MagicMock()
        mock_obsws.ReqClient.return_value = MagicMock()

        with patch.dict(sys.modules, {"obsws_python": mock_obsws}):
            obs_mod.init_obs()

        call_kwargs = mock_obsws.ReqClient.call_args.kwargs
        assert call_kwargs["host"] == "192.168.1.100"
        assert call_kwargs["port"] == 4455


class TestInitObsMalformedUrl:
    """URL の形が崩れていても起動を止めない。OBS は立ち絵のための任意の連携なので、無効にして続ける。

    WHY: _parse_ws_url は port が数字でないなどで ValueError になる。以前は try の外にあり、
         run_loop の起動が止まっていた（配信の主機能が動くのに、立ち絵の設定の誤字 1 つで始められない）。
    """

    @pytest.mark.parametrize("url", [
        "ws://127.0.0.1:abc",    # port が数字でない
        "ws://127.0.0.1:99999",  # port が範囲外
        "ws://[::1",             # IPv6 の括弧が閉じていない（urlparse の時点で ValueError）
        "ws://host:-1",
    ])
    def test_startup_is_not_stopped(self, monkeypatch, url):
        monkeypatch.setenv("L2_OBS_WS_URL", url)
        mock_obsws = MagicMock()

        with patch.dict(sys.modules, {"obsws_python": mock_obsws}):
            obs_mod.init_obs()  # 例外にならない

        mock_obsws.ReqClient.assert_not_called()
        assert obs_mod._client is None
        assert obs_mod._connected is False
        assert obs_mod._init_attempted is True

    def test_log_does_not_leak_host_port_or_the_value(self, monkeypatch, caplog):
        """ValueError の文面には port の文字列が入る。型の名前だけをログへ出す。"""
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://192.0.2.101:abc")
        monkeypatch.setenv("L2_OBS_WS_PASSWORD", "secretpass123")

        with patch.dict(sys.modules, {"obsws_python": MagicMock()}):
            with caplog.at_level("INFO", logger="lab_lounge.obs"):
                obs_mod.init_obs()

        all_messages = " ".join(r.getMessage() for r in caplog.records)
        assert "192.0.2.101" not in all_messages
        assert "abc" not in all_messages
        assert "secretpass123" not in all_messages
        assert "L2_OBS_WS_URL" in all_messages and "ValueError" in all_messages
        assert any(r.levelname == "WARNING" for r in caplog.records)


class TestInitObsDegradation:
    """init_obs の結果を obs_disconnected として数える（V2 の /status の帯「OBS 未接続」）。

    設定したのに繋がっていない状態だけを数える。URL を設定していない（OBS を使わない）のは、選んだ状態なので数えない。
    """

    @staticmethod
    def _sent() -> list[dict]:
        """degradation の送信先を、payload を集めるだけの関数にして返す。"""
        from lab_lounge import degradation

        sent: list[dict] = []
        degradation.configure(lambda event_type, payload: sent.append(payload))
        return sent

    @staticmethod
    def _down() -> dict:
        return {"kind": "obs_disconnected", "count": 1, "model": None, "status": None}

    def test_malformed_url_is_counted(self, monkeypatch):
        sent = self._sent()
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://127.0.0.1:abc")
        with patch.dict(sys.modules, {"obsws_python": MagicMock()}):
            obs_mod.init_obs()
        assert sent == [self._down()]

    def test_connection_failure_is_counted(self, monkeypatch):
        sent = self._sent()
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://localhost:4455")
        mock_obsws = MagicMock()
        mock_obsws.ReqClient.side_effect = ConnectionRefusedError("refused")
        with patch.dict(sys.modules, {"obsws_python": mock_obsws}):
            obs_mod.init_obs()
        assert sent == [self._down()]

    def test_missing_package_is_counted(self, monkeypatch):
        """URL を設定しているのに obsws-python がなければ、立ち絵は動かない。"""
        sent = self._sent()
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://localhost:4455")
        with patch.dict(sys.modules, {"obsws_python": None}):  # None を入れると、その import は ImportError になる
            obs_mod.init_obs()
        assert sent == [self._down()]

    def test_unset_url_is_not_counted(self, monkeypatch):
        """OBS を使わない構成（ダミー起動、OBS のない開発機）で、赤い帯を出さない。"""
        from lab_lounge import degradation

        sent = self._sent()
        monkeypatch.delenv("L2_OBS_WS_URL", raising=False)
        obs_mod.init_obs()
        assert sent == [] and degradation.snapshot() == {}

    def test_success_sends_nothing(self, monkeypatch):
        from lab_lounge import degradation

        sent = self._sent()
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://localhost:4455")
        mock_obsws = MagicMock()
        with patch.dict(sys.modules, {"obsws_python": mock_obsws}):
            obs_mod.init_obs()
        assert sent == [] and degradation.snapshot() == {}

    def test_reconnecting_sends_the_recovery(self, monkeypatch):
        """disconnect_obs の後の再接続が通れば、count 0（回復）を送って帯を消す。"""
        sent = self._sent()
        monkeypatch.setenv("L2_OBS_WS_URL", "ws://localhost:4455")
        failing = MagicMock()
        failing.ReqClient.side_effect = ConnectionRefusedError("refused")
        with patch.dict(sys.modules, {"obsws_python": failing}):
            obs_mod.init_obs()
        obs_mod.disconnect_obs()
        with patch.dict(sys.modules, {"obsws_python": MagicMock()}):
            obs_mod.init_obs()
        assert sent == [self._down(), {"kind": "obs_disconnected", "count": 0, "model": None, "status": None}]


# ─── set_pose ────────────────────────────────────────────────────


def _make_mock_client(item_ids: dict[tuple[str, str], int]) -> MagicMock:
    """
    `{(group_name, source_name): scene_item_id}` マッピングを返すモッククライアント。

    新実装の obs.py は GetGroupSceneItemList で group 全体を一括取得するため、
    `get_group_scene_item_list(group_name)` を mock してその group の全 item を
    list で返す。group が登録されていない場合は obsws-python と同様に例外を投げる。
    """
    from collections import defaultdict

    client = MagicMock()

    # item_ids を group 単位で再構成
    group_items: dict[str, list[dict]] = defaultdict(list)
    for (group, source), item_id in item_ids.items():
        group_items[group].append({"sourceName": source, "sceneItemId": item_id})

    def get_group_scene_item_list(group_name):
        items = group_items.get(group_name)
        if not items:
            raise OBSSDKRequestError(f"Group not found: {group_name}")
        resp = MagicMock()
        resp.scene_items = items
        return resp

    client.get_group_scene_item_list.side_effect = get_group_scene_item_list
    client.set_scene_item_enabled = MagicMock()
    return client


def _mimi_group_item_ids() -> dict[tuple[str, str], int]:
    """mimi グループの 5 ソース item_id マッピング。"""
    return {
        ("mimi", "mimi_neutral"): 1,
        ("mimi", "mimi_happy"): 2,
        ("mimi", "mimi_angry"): 3,
        ("mimi", "mimi_sad"): 4,
        ("mimi", "mimi_fun"): 5,
    }


class TestSetPose:
    def test_no_client_is_noop(self):
        """_client=None なら set_pose は no-op。"""
        obs_mod._reset_for_tests()
        obs_mod._init_attempted = True  # 遅延初期化をスキップ
        obs_mod.set_pose("mimi", "happy")  # should not raise

    def test_uses_group_name_as_scene_name(self):
        """set_scene_item_enabled にグループ名 (=slug) が渡される。"""
        client = _make_mock_client(_mimi_group_item_ids())
        obs_mod._set_client_for_tests(client, connected=True)

        obs_mod.set_pose("mimi", "happy")

        # 全ての set_scene_item_enabled 呼び出しで scene_name="mimi" になる
        calls = client.set_scene_item_enabled.call_args_list
        assert len(calls) == 5
        for call in calls:
            assert call.args[0] == "mimi", (
                f"scene_name should be 'mimi' (group), got {call.args[0]}"
            )

    def test_target_shown_others_hidden(self):
        """target pose を enabled=True、他を enabled=False にする。"""
        client = _make_mock_client(_mimi_group_item_ids())
        obs_mod._set_client_for_tests(client, connected=True)

        obs_mod.set_pose("mimi", "happy")

        # set_scene_item_enabled が 5 回呼ばれる
        assert client.set_scene_item_enabled.call_count == 5

        # mimi_happy (id=2) だけ enabled=True
        calls = client.set_scene_item_enabled.call_args_list
        happy_call = next(c for c in calls if c.args[1] == 2)
        assert happy_call.args[2] is True

        for other_id in [1, 3, 4, 5]:
            other_call = next(c for c in calls if c.args[1] == other_id)
            assert other_call.args[2] is False

    def test_unknown_pose_fallback_to_neutral(self):
        """未知の pose 値は neutral にフォールバック。"""
        client = _make_mock_client({
            ("mimi", "mimi_neutral"): 1,
            ("mimi", "mimi_happy"): 2,
        })
        obs_mod._set_client_for_tests(client, connected=True)

        obs_mod.set_pose("mimi", "ecstatic")

        # mimi_neutral (id=1) だけ True になる
        calls = client.set_scene_item_enabled.call_args_list
        neutral_call = next(c for c in calls if c.args[1] == 1)
        assert neutral_call.args[2] is True

    def test_empty_pose_fallback_to_neutral(self):
        """空文字 pose も neutral にフォールバック。"""
        client = _make_mock_client({("mimi", "mimi_neutral"): 1})
        obs_mod._set_client_for_tests(client, connected=True)

        obs_mod.set_pose("mimi", "")

        calls = client.set_scene_item_enabled.call_args_list
        assert len(calls) == 1
        assert calls[0].args[1] == 1
        assert calls[0].args[2] is True

    def test_target_group_not_found_noop(self):
        """キャラクターのグループが存在しなければ no-op。"""
        client = _make_mock_client({})  # 何もない
        obs_mod._set_client_for_tests(client, connected=True)

        obs_mod.set_pose("unknown_char", "happy")

        client.set_scene_item_enabled.assert_not_called()

    def test_group_loaded_once(self):
        """group は初回 set_pose で 1 度だけ一括ロードされ、以降は API 呼び出されない。"""
        client = _make_mock_client(_mimi_group_item_ids())
        obs_mod._set_client_for_tests(client, connected=True)

        obs_mod.set_pose("mimi", "happy")
        # 初回: get_group_scene_item_list が 1 回呼ばれる
        assert client.get_group_scene_item_list.call_count == 1

        obs_mod.set_pose("mimi", "sad")
        # 2 回目: API は呼ばれない (cache から取得)
        assert client.get_group_scene_item_list.call_count == 1

        obs_mod.set_pose("mimi", "neutral")
        # 3 回目も同じ
        assert client.get_group_scene_item_list.call_count == 1

    def test_cache_is_per_group(self):
        """キャッシュはグループ単位で分離される (mimi と chisame で別々の API call)。"""
        client = _make_mock_client({
            **_mimi_group_item_ids(),
            ("chisame", "chisame_neutral"): 10,
            ("chisame", "chisame_happy"): 11,
            ("chisame", "chisame_angry"): 12,
            ("chisame", "chisame_sad"): 13,
            ("chisame", "chisame_fun"): 14,
        })
        obs_mod._set_client_for_tests(client, connected=True)

        obs_mod.set_pose("mimi", "happy")
        # mimi の初回ロードのみ
        assert client.get_group_scene_item_list.call_count == 1

        obs_mod.set_pose("chisame", "happy")
        # chisame の初回ロード → 2 回目
        assert client.get_group_scene_item_list.call_count == 2

        obs_mod.set_pose("chisame", "sad")
        # 同 chisame は cache 済み → 増えない
        assert client.get_group_scene_item_list.call_count == 2

    def _aruka_groups(self, *groups: str) -> MagicMock:
        """アルカの立ち絵 2 枚が、渡した名前のグループごとに入っている OBS。番号は 10 の位がグループの順。"""
        client = _make_mock_client({
            (group, f"aruka_{pose}"): 10 * tens + ones
            for tens, group in enumerate(groups, 1) for ones, pose in enumerate(("neutral", "special_misty"))
        })
        client.get_group_list.return_value.groups = ["mimi", *groups]
        obs_mod._set_client_for_tests(client, connected=True)
        return client

    def test_copied_groups_are_switched_too(self):
        """OBS で複製したグループ（「aruka 2」など）も、元と一緒に替える。名前が似ているだけの物には触らない。"""
        client = self._aruka_groups("aruka", "aruka 2", "aruka 12", "aruka old", "aruka2")

        obs_mod.set_pose("aruka", "special_misty")

        assert {call.args for call in client.set_scene_item_enabled.call_args_list} == {
            ("aruka", 10, False), ("aruka", 11, True), ("aruka 2", 20, False), ("aruka 2", 21, True),
            ("aruka 12", 30, False), ("aruka 12", 31, True),
        }
        obs_mod.set_pose("aruka", "neutral")
        assert client.get_group_list.call_count == 1  # グループの一覧を聞くのは、最初だけ

    def test_refusal_in_one_group_does_not_stop_the_copy(self, caplog):
        """元のグループで断られても、写しは替える。全部は替わっていないので、「完了」とは書かない。"""
        client = self._aruka_groups("aruka", "aruka 2")

        def refuse_the_original(group, item_id, enabled):
            if group == "aruka":
                raise OBSSDKRequestError("API error")

        client.set_scene_item_enabled.side_effect = refuse_the_original
        with caplog.at_level("INFO", logger=obs_mod.logger.name):
            obs_mod.set_pose("aruka", "special_misty")

        assert ("aruka 2", 21, True) in {call.args for call in client.set_scene_item_enabled.call_args_list}
        assert "切替失敗" in caplog.text and "切替完了" not in caplog.text
        obs_mod.set_pose("aruka", "neutral")
        assert client.get_group_list.call_count == 2  # OBS で作り直したのかもしれないので、一覧も聞き直す

    def test_refused_group_list_leaves_the_original(self):
        """グループの一覧を断られたら、元のグループだけを替える。つなぎ直しもしない。"""
        client = self._aruka_groups("aruka", "aruka 2")
        client.get_group_list.side_effect = OBSSDKRequestError("API error")

        obs_mod.set_pose("aruka", "special_misty")

        assert {call.args[0] for call in client.set_scene_item_enabled.call_args_list} == {"aruka"}
        assert obs_mod._connected is True

    def test_set_scene_item_enabled_failure_logged_not_raised(self):
        """set_scene_item_enabled が断られても例外を伝播させない。つなぎ直しもしない。"""
        client = _make_mock_client({
            ("mimi", "mimi_neutral"): 1,
            ("mimi", "mimi_happy"): 2,
        })
        client.set_scene_item_enabled.side_effect = OBSSDKRequestError("API error")
        obs_mod._set_client_for_tests(client, connected=True)

        # should not raise
        obs_mod.set_pose("mimi", "happy")
        assert obs_mod._connected is True

    def test_all_valid_poses_accepted(self):
        """5 種の pose 値を全て受け付ける。"""
        client = _make_mock_client(_mimi_group_item_ids())
        obs_mod._set_client_for_tests(client, connected=True)

        for pose in ("neutral", "happy", "angry", "sad", "fun"):
            obs_mod.set_pose("mimi", pose)  # should not raise

    def test_lazy_init_on_first_call(self, monkeypatch):
        """set_pose が init_obs を呼んでいない状態で呼ばれたら遅延初期化する。"""
        obs_mod._reset_for_tests()
        monkeypatch.delenv("L2_OBS_WS_URL", raising=False)

        obs_mod.set_pose("mimi", "happy")  # no-op (URL 未設定)

        # init_attempted が True になっている
        assert obs_mod._init_attempted is True


# ─── VALID_POSES 定数 ────────────────────────────────────────────


class TestValidPoses:
    def test_contains_base_poses(self):
        """base 5 個 (neutral/happy/angry/sad/fun) は必ず含まれる。"""
        for pose in ("neutral", "happy", "angry", "sad", "fun"):
            assert pose in obs_mod.VALID_POSES

    def test_contains_mimi_specials(self):
        """mimi 固有の special pose が含まれる (system_mimi.txt と同期)。"""
        for pose in ("special_sulky", "special_pondering", "special_amused"):
            assert pose in obs_mod.VALID_POSES

    def test_contains_chisame_specials(self):
        """chisame 固有の special pose が含まれる (system_chisame.txt と同期)。"""
        for pose in ("special_overdrive", "special_doya", "special_bosoboso"):
            assert pose in obs_mod.VALID_POSES

    def test_contains_sakura_specials(self):
        """sakura 固有の special pose が含まれる (system_sakura.txt と同期)。"""
        for pose in ("special_whisper", "special_cool"):
            assert pose in obs_mod.VALID_POSES

    def test_contains_every_pose_the_personas_list(self):
        """どのキャラの設定文にある立ち絵の名前も、OBS へ送れる。同梱のサンプルの設定文も見る。

        WHY: 一覧に無い名前は neutral に替えて送るので、設定文だけに足した立ち絵は、画面に出ない。アルカの
             special_misty がそうなっていた。上の 4 つは名前を並べただけなので、足し忘れに気づけない。
        """
        from lab_lounge.characters import _PROMPTS_DIR, CHARACTER_REGISTRY, load_system_prompt
        prompts = {slug: load_system_prompt(config) for slug, config in CHARACTER_REGISTRY.items()}
        prompts |= {path.name: path.read_text(encoding="utf-8") for path in (_PROMPTS_DIR / "samples").glob("*.md")}
        missing = {}
        for slug, prompt in prompts.items():
            listed = re.search(r'"pose"\s*:\s*"<([\w|]+)>"', prompt)
            names = set(listed[1].split("|")) if listed else set()  # octamaid の設定文には、一覧が無い
            if names - obs_mod.VALID_POSES:
                missing[slug] = names - obs_mod.VALID_POSES
        assert missing == {}
